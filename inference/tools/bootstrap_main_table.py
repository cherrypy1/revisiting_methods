#!/usr/bin/env python3
"""Bootstrap confidence intervals for the ECCV main result table.

The sampling unit is a prompt. Multiple generated samples for one GenEval
prompt are averaged before prompts are resampled. GenEval is bootstrapped
within categories and then macro-averaged. OneIG text recomputes the official
nonlinear ED/CR/WAC aggregate for every bootstrap replicate.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import zlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np


METHOD_ORDER = [
    "no_cfg", "cfg", "cfgpp", "cfg0s", "apg",
    "tcfg", "sag", "seg", "oseg", "pag",
]
METHOD_LABEL = {
    "no_cfg": "no-CFG",
    "cfg": "CFG",
    "cfgpp": "CFG++",
    "cfg0s": "CFG-Zero*",
    "apg": "APG",
    "tcfg": "TCFG",
    "sag": "SAG",
    "seg": "SEG",
    "oseg": "OSEG",
    "pag": "PAG",
}
CONFIG_ALIASES = {
    "no_cfg": "no_cfg",
    "cfg": "cfg",
    "cfgpp": "cfgpp",
    "cfg0s": "cfg0s",
    "apg": "apg",
    "tcfg": "tcfg",
    "sag": "sag",
    "seg": "seg",
    "seg_sigma10": "seg",
    "seg_sigma10_cfg3": "seg",
    "oseg": "oseg",
    "pag": "pag",
}
MODEL_ALIASES = {
    "sd35": "sd35",
    "flux2_klein_base": "flux",
}
MODEL_ORDER = ["sd35", "flux"]
MODEL_LABEL = {"sd35": "SD3.5", "flux": "FLUX.2"}
METRIC_ORDER = ["ge", "dpg", "obj", "txt", "rsn"]
METRIC_LABEL = {
    "ge": "GE",
    "dpg": "DPG",
    "obj": "Obj",
    "txt": "Txt",
    "rsn": "Rsn",
}
GENEVAL_CATEGORY_ORDER = [
    "single_object", "two_object", "counting", "colors", "position", "color_attr",
]
GENEVAL_CATEGORY_LABEL = {
    "single_object": "single",
    "two_object": "two",
    "counting": "count",
    "colors": "color",
    "position": "pos",
    "color_attr": "attr",
}


@dataclass(frozen=True)
class Record:
    model: str
    method: str
    bench: str
    category: str
    prompt_id: str
    sample_idx: int
    metrics: dict
    path: Path


@dataclass
class Cell:
    model: str
    method: str
    metric: str
    n_prompts: int
    n_samples: int
    estimate: float
    ci_low: float
    ci_high: float
    prompt_ids: set[str]


@dataclass
class BenchmarkMargin:
    model: str
    metric: str
    n_prompts: int
    n_methods: int
    margin: float


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Compute prompt-level percentile bootstrap CIs for the main table."
    )
    parser.add_argument(
        "--scores-root",
        type=Path,
        default=repo_root / "results" / "per_prompt",
        help="synced score tree (default: results/per_prompt)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=repo_root / "results" / "bootstrap",
        help="output directory (default: results/bootstrap)",
    )
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument(
        "--models",
        default="flux",
        help="comma-separated subset of: sd35,flux",
    )
    parser.add_argument(
        "--methods",
        default=",".join(METHOD_ORDER),
        help="comma-separated method keys",
    )
    parser.add_argument(
        "--margin-methods",
        default=",".join(method for method in METHOD_ORDER if method != "no_cfg"),
        help="methods pooled into paired benchmark margins (default: guided methods and CFG)",
    )
    return parser.parse_args()


def normalize_method(value: str) -> str | None:
    return CONFIG_ALIASES.get(value)


def load_records(root: Path) -> list[Record]:
    if not root.is_dir():
        raise SystemExit(
            f"score directory does not exist: {root}\n"
            "run tools/sync_per_prompt_scores.sh first"
        )

    records: dict[tuple, Record] = {}
    for path in sorted(root.rglob("sample_*.json")):
        if "_evalwork" in path.parts:
            continue
        try:
            raw = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            print(f"warning: cannot read {path}: {exc}", file=sys.stderr)
            continue

        model = MODEL_ALIASES.get(str(raw.get("model", "")))
        method = normalize_method(str(raw.get("config", "")))
        metrics = raw.get("metrics") or {}
        if model is None or method is None or not isinstance(metrics, dict) or not metrics:
            continue

        try:
            record = Record(
                model=model,
                method=method,
                bench=str(raw["bench"]),
                category=str(raw["category"]),
                prompt_id=str(raw["prompt_id"]),
                sample_idx=int(raw.get("sample_idx", 0)),
                metrics=metrics,
                path=path,
            )
        except (KeyError, TypeError, ValueError) as exc:
            print(f"warning: malformed sidecar {path}: {exc}", file=sys.stderr)
            continue

        key = (
            record.model, record.method, record.bench, record.category,
            record.prompt_id, record.sample_idx,
        )
        previous = records.get(key)
        if previous is not None and previous.metrics != record.metrics:
            raise SystemExit(
                "conflicting duplicate metrics for "
                f"{key}:\n  {previous.path}\n  {record.path}"
            )
        records[key] = record

    if not records:
        raise SystemExit(f"no evaluated sample_*.json sidecars found under {root}")
    return list(records.values())


def load_text_weights(root: Path) -> dict[str, int]:
    path = root / "_metadata" / "oneig" / "text_content.csv"
    if not path.is_file():
        raise SystemExit(
            f"missing OneIG text metadata: {path}\n"
            "rerun sync_per_prompt_scores.sh so text WAC can be weighted correctly"
        )

    counts = {}
    pattern = re.compile(
        r"[^\u4e00-\u9fa5a-zA-Z0-9\sàâäéèêëîïôöùûüçÀÂÄÉÈÊËÎÏÔÖÙÛÜÇ]"
    )
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            cleaned = pattern.sub("", row.get("text_content", ""))
            normalized = re.sub(r"\s+", " ", cleaned).strip()
            counts[str(row["id"])] = max(1, len(normalized.split()))
    return counts


def cell_rng(seed: int, model: str, method: str, metric: str) -> np.random.Generator:
    salt = zlib.crc32(f"{model}:{method}:{metric}".encode())
    return np.random.default_rng((seed + salt) % (2**32))


def percentile_interval(draws: np.ndarray, confidence: float) -> tuple[float, float]:
    tail = (1.0 - confidence) / 2.0
    low, high = np.quantile(draws, [tail, 1.0 - tail])
    return float(low), float(high)


def bootstrap_mean(
    values: np.ndarray,
    count: int,
    rng: np.random.Generator,
    chunk_size: int,
) -> np.ndarray:
    n = len(values)
    draws = np.empty(count, dtype=float)
    for start in range(0, count, chunk_size):
        size = min(chunk_size, count - start)
        indices = rng.integers(0, n, size=(size, n))
        draws[start:start + size] = values[indices].mean(axis=1)
    return draws


def prompt_means(records: list[Record], key: str) -> tuple[list[str], np.ndarray, int]:
    grouped: dict[str, list[float]] = defaultdict(list)
    n_samples = 0
    for record in records:
        if key not in record.metrics:
            continue
        try:
            grouped[record.prompt_id].append(float(record.metrics[key]))
            n_samples += 1
        except (TypeError, ValueError):
            continue
    ids = sorted(grouped)
    values = np.asarray([np.mean(grouped[prompt_id]) for prompt_id in ids], dtype=float)
    return ids, values, n_samples


def geneval_cell(
    records: list[Record],
    count: int,
    rng: np.random.Generator,
    chunk_size: int,
) -> tuple[float, np.ndarray, set[str], int]:
    grouped: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    n_samples = 0
    for record in records:
        if record.bench != "geneval" or "correct" not in record.metrics:
            continue
        category = str(record.metrics.get("tag") or record.category)
        grouped[category][record.prompt_id].append(float(record.metrics["correct"]))
        n_samples += 1

    categories: dict[str, np.ndarray] = {}
    prompt_ids = set()
    for category, prompts in grouped.items():
        ids = sorted(prompts)
        categories[category] = np.asarray(
            [np.mean(prompts[prompt_id]) for prompt_id in ids], dtype=float
        )
        prompt_ids.update(f"{category}/{prompt_id}" for prompt_id in ids)
    if not categories:
        raise ValueError("no GenEval metrics")

    estimate = float(np.mean([values.mean() for values in categories.values()]))
    draws = np.empty(count, dtype=float)
    for start in range(0, count, chunk_size):
        size = min(chunk_size, count - start)
        chunk = np.zeros(size, dtype=float)
        for values in categories.values():
            indices = rng.integers(0, len(values), size=(size, len(values)))
            chunk += values[indices].mean(axis=1)
        draws[start:start + size] = chunk / len(categories)
    return estimate, draws, prompt_ids, n_samples


def mean_cell(
    records: list[Record],
    bench: str,
    category: str | None,
    key: str,
    scale: float,
    count: int,
    rng: np.random.Generator,
    chunk_size: int,
) -> tuple[float, np.ndarray, set[str], int]:
    selected = [
        record for record in records
        if record.bench == bench and (category is None or record.category == category)
    ]
    ids, values, n_samples = prompt_means(selected, key)
    if not ids:
        raise ValueError(f"no {bench}/{category or '*'} metrics")
    estimate = float(values.mean() * scale)
    draws = bootstrap_mean(values, count, rng, chunk_size) * scale
    return estimate, draws, set(ids), n_samples


def oneig_text_cell(
    records: list[Record],
    weights_by_id: dict[str, int],
    count: int,
    rng: np.random.Generator,
    chunk_size: int,
) -> tuple[float, np.ndarray, set[str], int]:
    grouped: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    n_samples = 0
    for record in records:
        if record.bench != "oneig" or record.category != "text":
            continue
        if not all(key in record.metrics for key in ("ED", "CR", "WAC")):
            continue
        try:
            for key in ("ED", "CR", "WAC"):
                grouped[record.prompt_id][key].append(float(record.metrics[key]))
            n_samples += 1
        except (TypeError, ValueError):
            continue

    ids = sorted(grouped)
    if not ids:
        raise ValueError("no OneIG text metrics")
    missing = [prompt_id for prompt_id in ids if prompt_id not in weights_by_id]
    if missing:
        raise ValueError(f"missing text word counts for prompt ids: {missing[:10]}")

    ed = np.asarray([np.mean(grouped[prompt_id]["ED"]) for prompt_id in ids])
    cr = np.asarray([np.mean(grouped[prompt_id]["CR"]) for prompt_id in ids])
    wac = np.asarray([np.mean(grouped[prompt_id]["WAC"]) for prompt_id in ids])
    weights = np.asarray([weights_by_id[prompt_id] for prompt_id in ids], dtype=float)

    def score(ed_mean: np.ndarray, cr_mean: np.ndarray, wac_mean: np.ndarray) -> np.ndarray:
        return 1.0 - np.minimum(100.0, ed_mean) * (1.0 - cr_mean) * (1.0 - wac_mean) / 100.0

    estimate = float(score(ed.mean(), cr.mean(), np.average(wac, weights=weights)))
    draws = np.empty(count, dtype=float)
    n = len(ids)
    for start in range(0, count, chunk_size):
        size = min(chunk_size, count - start)
        indices = rng.integers(0, n, size=(size, n))
        sampled_weights = weights[indices]
        sampled_wac = np.sum(wac[indices] * sampled_weights, axis=1) / np.sum(
            sampled_weights, axis=1
        )
        draws[start:start + size] = score(
            ed[indices].mean(axis=1),
            cr[indices].mean(axis=1),
            sampled_wac,
        )
    return estimate, draws, set(ids), n_samples


def grouped_prompt_values(
    records: list[Record],
    model: str,
    method: str,
    bench: str,
    category: str | None,
    key: str,
) -> dict[str, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for record in records:
        if record.model != model or record.method != method or record.bench != bench:
            continue
        if category is not None and record.category != category:
            continue
        if key not in record.metrics:
            continue
        grouped[record.prompt_id].append(float(record.metrics[key]))
    return {prompt_id: float(np.mean(values)) for prompt_id, values in grouped.items()}


def aligned_mean_draws(
    records: list[Record],
    model: str,
    methods: list[str],
    bench: str,
    category: str | None,
    key: str,
    scale: float,
    count: int,
    rng: np.random.Generator,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    values_by_method = {
        method: grouped_prompt_values(records, model, method, bench, category, key)
        for method in methods
    }
    common = set.intersection(*(set(values) for values in values_by_method.values()))
    if not common:
        raise ValueError(f"no common prompts for {bench}/{category or '*'}")
    ids = sorted(common)
    values = np.asarray([
        [values_by_method[method][prompt_id] for prompt_id in ids]
        for method in methods
    ])
    points = values.mean(axis=1) * scale
    draws = np.empty((len(methods), count), dtype=float)
    for start in range(0, count, chunk_size):
        size = min(chunk_size, count - start)
        indices = rng.integers(0, len(ids), size=(size, len(ids)))
        for method_idx, method_values in enumerate(values):
            draws[method_idx, start:start + size] = (
                method_values[indices].mean(axis=1) * scale
            )
    return points, draws, len(ids)


def aligned_geneval_draws(
    records: list[Record],
    model: str,
    methods: list[str],
    count: int,
    rng: np.random.Generator,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    by_method: dict[str, dict[str, dict[str, list[float]]]] = {
        method: defaultdict(lambda: defaultdict(list)) for method in methods
    }
    for record in records:
        if record.model != model or record.method not in by_method:
            continue
        if record.bench != "geneval" or "correct" not in record.metrics:
            continue
        category = str(record.metrics.get("tag") or record.category)
        by_method[record.method][category][record.prompt_id].append(
            float(record.metrics["correct"])
        )

    categories = set.intersection(*(set(value) for value in by_method.values()))
    if not categories:
        raise ValueError("no common GenEval categories")
    points = np.zeros(len(methods), dtype=float)
    draws = np.zeros((len(methods), count), dtype=float)
    n_prompts = 0
    for category in sorted(categories):
        prompt_maps = []
        for method in methods:
            prompt_maps.append({
                prompt_id: float(np.mean(values))
                for prompt_id, values in by_method[method][category].items()
            })
        common = set.intersection(*(set(values) for values in prompt_maps))
        if not common:
            raise ValueError(f"no common GenEval prompts in {category}")
        ids = sorted(common)
        values = np.asarray([
            [prompt_map[prompt_id] for prompt_id in ids]
            for prompt_map in prompt_maps
        ])
        points += values.mean(axis=1)
        n_prompts += len(ids)
        for start in range(0, count, chunk_size):
            size = min(chunk_size, count - start)
            indices = rng.integers(0, len(ids), size=(size, len(ids)))
            for method_idx, method_values in enumerate(values):
                draws[method_idx, start:start + size] += method_values[indices].mean(axis=1)
    points /= len(categories)
    draws /= len(categories)
    return points, draws, n_prompts


def aligned_text_draws(
    records: list[Record],
    model: str,
    methods: list[str],
    weights_by_id: dict[str, int],
    count: int,
    rng: np.random.Generator,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    grouped: dict[str, dict[str, dict[str, list[float]]]] = {
        method: defaultdict(lambda: defaultdict(list)) for method in methods
    }
    for record in records:
        if record.model != model or record.method not in grouped:
            continue
        if record.bench != "oneig" or record.category != "text":
            continue
        if not all(key in record.metrics for key in ("ED", "CR", "WAC")):
            continue
        for key in ("ED", "CR", "WAC"):
            grouped[record.method][record.prompt_id][key].append(
                float(record.metrics[key])
            )

    common = set.intersection(*(set(value) for value in grouped.values()))
    if not common:
        raise ValueError("no common OneIG text prompts")
    ids = sorted(common)
    missing = [prompt_id for prompt_id in ids if prompt_id not in weights_by_id]
    if missing:
        raise ValueError(f"missing text word counts for prompt ids: {missing[:10]}")
    weights = np.asarray([weights_by_id[prompt_id] for prompt_id in ids], dtype=float)
    arrays = {}
    for method in methods:
        arrays[method] = {
            key: np.asarray([
                np.mean(grouped[method][prompt_id][key]) for prompt_id in ids
            ])
            for key in ("ED", "CR", "WAC")
        }

    def score(ed_mean, cr_mean, wac_mean):
        return 1.0 - np.minimum(100.0, ed_mean) * (1.0 - cr_mean) * (1.0 - wac_mean) / 100.0

    points = np.asarray([
        score(
            arrays[method]["ED"].mean(),
            arrays[method]["CR"].mean(),
            np.average(arrays[method]["WAC"], weights=weights),
        )
        for method in methods
    ])
    draws = np.empty((len(methods), count), dtype=float)
    for start in range(0, count, chunk_size):
        size = min(chunk_size, count - start)
        indices = rng.integers(0, len(ids), size=(size, len(ids)))
        sampled_weights = weights[indices]
        weight_sums = sampled_weights.sum(axis=1)
        for method_idx, method in enumerate(methods):
            values = arrays[method]
            sampled_wac = np.sum(
                values["WAC"][indices] * sampled_weights, axis=1
            ) / weight_sums
            draws[method_idx, start:start + size] = score(
                values["ED"][indices].mean(axis=1),
                values["CR"][indices].mean(axis=1),
                sampled_wac,
            )
    return points, draws, len(ids)


def compute_benchmark_margin(
    records: list[Record],
    model: str,
    methods: list[str],
    metric: str,
    text_weights: dict[str, int],
    args: argparse.Namespace,
) -> BenchmarkMargin:
    if "cfg" not in methods:
        raise ValueError("CFG is required for paired benchmark margins")
    rng = np.random.default_rng(
        (args.seed + zlib.crc32(f"gate:{model}:{metric}".encode())) % (2**32)
    )
    if metric == "ge":
        points, draws, n_prompts = aligned_geneval_draws(
            records, model, methods, args.bootstrap, rng, args.chunk_size
        )
    elif metric == "dpg":
        points, draws, n_prompts = aligned_mean_draws(
            records, model, methods, "dpg", None, "dpg", 100.0,
            args.bootstrap, rng, args.chunk_size,
        )
    elif metric == "obj":
        points, draws, n_prompts = aligned_mean_draws(
            records, model, methods, "oneig", "object", "alignment", 1.0,
            args.bootstrap, rng, args.chunk_size,
        )
    elif metric == "txt":
        points, draws, n_prompts = aligned_text_draws(
            records, model, methods, text_weights,
            args.bootstrap, rng, args.chunk_size,
        )
    elif metric == "rsn":
        points, draws, n_prompts = aligned_mean_draws(
            records, model, methods, "oneig", "reasoning", "reasoning", 1.0,
            args.bootstrap, rng, args.chunk_size,
        )
    else:
        raise ValueError(f"unknown metric: {metric}")

    cfg_idx = methods.index("cfg")
    keep = [idx for idx in range(len(methods)) if idx != cfg_idx]
    observed_delta = points[keep] - points[cfg_idx]
    bootstrap_delta = draws[keep] - draws[cfg_idx]
    errors = bootstrap_delta - observed_delta[:, None]
    margin = float(np.quantile(np.abs(errors), args.confidence))
    return BenchmarkMargin(
        model=model,
        metric=metric,
        n_prompts=n_prompts,
        n_methods=len(keep),
        margin=margin,
    )


def compute_geneval_category_margin(
    records: list[Record],
    model: str,
    methods: list[str],
    category: str,
    args: argparse.Namespace,
) -> BenchmarkMargin:
    if "cfg" not in methods:
        raise ValueError("CFG is required for paired benchmark margins")
    rng = np.random.default_rng(
        (
            args.seed
            + zlib.crc32(f"gate:{model}:geneval:{category}".encode())
        ) % (2**32)
    )
    points, draws, n_prompts = aligned_mean_draws(
        records,
        model,
        methods,
        "geneval",
        category,
        "correct",
        1.0,
        args.bootstrap,
        rng,
        args.chunk_size,
    )
    cfg_idx = methods.index("cfg")
    keep = [idx for idx in range(len(methods)) if idx != cfg_idx]
    observed_delta = points[keep] - points[cfg_idx]
    bootstrap_delta = draws[keep] - draws[cfg_idx]
    errors = bootstrap_delta - observed_delta[:, None]
    return BenchmarkMargin(
        model=model,
        metric=category,
        n_prompts=n_prompts,
        n_methods=len(keep),
        margin=float(np.quantile(np.abs(errors), args.confidence)),
    )


def compute_cell(
    records: list[Record],
    model: str,
    method: str,
    metric: str,
    text_weights: dict[str, int],
    args: argparse.Namespace,
) -> Cell:
    subset = [record for record in records if record.model == model and record.method == method]
    rng = cell_rng(args.seed, model, method, metric)

    if metric == "ge":
        estimate, draws, prompt_ids, n_samples = geneval_cell(
            subset, args.bootstrap, rng, args.chunk_size
        )
    elif metric == "dpg":
        estimate, draws, prompt_ids, n_samples = mean_cell(
            subset, "dpg", None, "dpg", 100.0,
            args.bootstrap, rng, args.chunk_size,
        )
    elif metric == "obj":
        estimate, draws, prompt_ids, n_samples = mean_cell(
            subset, "oneig", "object", "alignment", 1.0,
            args.bootstrap, rng, args.chunk_size,
        )
    elif metric == "txt":
        estimate, draws, prompt_ids, n_samples = oneig_text_cell(
            subset, text_weights, args.bootstrap, rng, args.chunk_size
        )
    elif metric == "rsn":
        estimate, draws, prompt_ids, n_samples = mean_cell(
            subset, "oneig", "reasoning", "reasoning", 1.0,
            args.bootstrap, rng, args.chunk_size,
        )
    else:
        raise ValueError(f"unknown metric: {metric}")

    low, high = percentile_interval(draws, args.confidence)
    return Cell(
        model=model,
        method=method,
        metric=metric,
        n_prompts=len(prompt_ids),
        n_samples=n_samples,
        estimate=estimate,
        ci_low=low,
        ci_high=high,
        prompt_ids=prompt_ids,
    )


def format_number(metric: str, value: float) -> str:
    return f"{value:.2f}" if metric == "dpg" else f"{value:.3f}"


def write_csv(
    path: Path,
    cells: dict[tuple[str, str, str], Cell],
    models: list[str],
    methods: list[str],
) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "model", "method", "metric", "n_prompts", "n_samples",
            "estimate", "ci_low", "ci_high",
        ])
        for model in models:
            for method in methods:
                for metric in METRIC_ORDER:
                    cell = cells.get((model, method, metric))
                    if cell is None:
                        continue
                    writer.writerow([
                        model, method, metric, cell.n_prompts, cell.n_samples,
                        f"{cell.estimate:.8f}", f"{cell.ci_low:.8f}",
                        f"{cell.ci_high:.8f}",
                    ])


def display_cell(cell: Cell | None) -> str:
    if cell is None:
        return "--"
    estimate = format_number(cell.metric, cell.estimate)
    low = format_number(cell.metric, cell.ci_low)
    high = format_number(cell.metric, cell.ci_high)
    return f"{estimate} [{low}, {high}]"


def write_markdown(
    path: Path,
    cells: dict[tuple[str, str, str], Cell],
    models: list[str],
    methods: list[str],
) -> None:
    headers = ["Method"] + [
        f"{MODEL_LABEL[model]}-{METRIC_LABEL[metric]}"
        for model in models for metric in METRIC_ORDER
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] + ["---:" for _ in headers[1:]]) + "|",
    ]
    for method in methods:
        values = [METHOD_LABEL[method]]
        for model in models:
            for metric in METRIC_ORDER:
                values.append(display_cell(cells.get((model, method, metric))))
        lines.append("| " + " | ".join(values) + " |")
    path.write_text("\n".join(lines) + "\n")


def write_latex(
    path: Path,
    cells: dict[tuple[str, str, str], Cell],
    models: list[str],
    methods: list[str],
) -> None:
    lines = [
        "% Generated by bootstrap_main_table.py.",
        "% Suggested definition:",
        "% \\newcommand{\\bootci}[3]{\\shortstack{#1\\\\[-1pt]\\tiny[#2, #3]}}",
    ]
    for method in methods:
        values = []
        for model in models:
            for metric in METRIC_ORDER:
                cell = cells.get((model, method, metric))
                if cell is None:
                    values.append("--")
                    continue
                values.append(
                    "\\bootci{%s}{%s}{%s}" % (
                        format_number(metric, cell.estimate),
                        format_number(metric, cell.ci_low),
                        format_number(metric, cell.ci_high),
                    )
                )
        lines.append(f"{METHOD_LABEL[method]} & " + " & ".join(values) + r" \\")
    path.write_text("\n".join(lines) + "\n")


def write_benchmark_margins(
    out_dir: Path,
    margins: dict[tuple[str, str], BenchmarkMargin],
    models: list[str],
    confidence: float,
) -> None:
    confidence_label = f"{confidence * 100:g}%"
    csv_path = out_dir / "benchmark_gates.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "model", "metric", "n_prompts", "n_compared_methods",
            "confidence", "common_margin",
        ])
        for model in models:
            for metric in METRIC_ORDER:
                margin = margins.get((model, metric))
                if margin is None:
                    continue
                writer.writerow([
                    model, metric, margin.n_prompts, margin.n_methods,
                    f"{confidence:.6f}", f"{margin.margin:.8f}",
                ])

    lines = [
        f"| Model | Metric | N prompts | Common {confidence_label} paired $\\Delta$ margin |",
        "|---|---|---:|---:|",
    ]
    for model in models:
        for metric in METRIC_ORDER:
            margin = margins.get((model, metric))
            if margin is None:
                continue
            lines.append(
                f"| {MODEL_LABEL[model]} | {METRIC_LABEL[metric]} | "
                f"{margin.n_prompts} | ±{format_number(metric, margin.margin)} |"
            )
    (out_dir / "benchmark_gates.md").write_text("\n".join(lines) + "\n")

    latex = [
        f"% FLUX benchmark-level {confidence_label} paired margins relative to CFG.",
        "% Insert after the metric-name header row.",
    ]
    for model in models:
        values = []
        for metric in METRIC_ORDER:
            margin = margins.get((model, metric))
            values.append(
                "--" if margin is None else f"$\\pm${format_number(metric, margin.margin)}"
            )
        latex.append(
            f"{MODEL_LABEL[model]} {confidence_label.replace('%', '\\%')} $\\Delta$ margin & "
            + " & ".join(values) + r" \\"
        )
    (out_dir / "benchmark_gate_rows.tex").write_text("\n".join(latex) + "\n")


def write_geneval_category_margins(
    out_dir: Path,
    margins: dict[tuple[str, str], BenchmarkMargin],
    overall_margins: dict[tuple[str, str], BenchmarkMargin],
    models: list[str],
    confidence: float,
) -> None:
    csv_path = out_dir / "appendix_geneval_margins.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "model", "category", "n_prompts", "n_compared_methods",
            "confidence", "common_margin",
        ])
        for model in models:
            for category in GENEVAL_CATEGORY_ORDER:
                margin = margins.get((model, category))
                if margin is None:
                    continue
                writer.writerow([
                    model,
                    category,
                    margin.n_prompts,
                    margin.n_methods,
                    f"{confidence:.6f}",
                    f"{margin.margin:.8f}",
                ])
            overall = overall_margins.get((model, "ge"))
            if overall is not None:
                writer.writerow([
                    model,
                    "overall",
                    overall.n_prompts,
                    overall.n_methods,
                    f"{confidence:.6f}",
                    f"{overall.margin:.8f}",
                ])

    latex = [
        "% Generated by bootstrap_main_table.py.",
        "% GenEval category-level paired margins relative to CFG.",
    ]
    for model in models:
        values = []
        for category in GENEVAL_CATEGORY_ORDER:
            margin = margins.get((model, category))
            values.append("--" if margin is None else f"$\\pm${margin.margin:.3f}")
        overall = overall_margins.get((model, "ge"))
        values.append("--" if overall is None else f"$\\pm${overall.margin:.3f}")
        latex.append(
            f"{MODEL_LABEL[model]} {confidence * 100:g}\\% $\\Delta$ margin & "
            + " & ".join(values)
            + r" \\"
        )
    (out_dir / "appendix_geneval_margin_rows.tex").write_text(
        "\n".join(latex) + "\n"
    )


def warn_prompt_mismatches(
    cells: dict[tuple[str, str, str], Cell],
    models: list[str],
    methods: list[str],
) -> None:
    for model in models:
        for metric in METRIC_ORDER:
            reference = cells.get((model, "cfg", metric))
            if reference is None:
                continue
            for method in methods:
                cell = cells.get((model, method, metric))
                if cell is None:
                    continue
                missing = reference.prompt_ids - cell.prompt_ids
                extra = cell.prompt_ids - reference.prompt_ids
                if missing or extra:
                    print(
                        f"warning: {model}/{metric}/{method} prompt set differs from CFG "
                        f"(missing={len(missing)}, extra={len(extra)})",
                        file=sys.stderr,
                    )


def main() -> None:
    args = parse_args()
    if args.bootstrap < 100:
        raise SystemExit("--bootstrap must be at least 100")
    if not 0.0 < args.confidence < 1.0:
        raise SystemExit("--confidence must be between 0 and 1")
    if args.chunk_size < 1:
        raise SystemExit("--chunk-size must be positive")

    models = [value.strip() for value in args.models.split(",") if value.strip()]
    methods = [value.strip() for value in args.methods.split(",") if value.strip()]
    margin_methods = [
        value.strip() for value in args.margin_methods.split(",") if value.strip()
    ]
    unknown_models = set(models) - set(MODEL_ORDER)
    unknown_methods = set(methods) - set(METHOD_ORDER)
    unknown_margin_methods = set(margin_methods) - set(METHOD_ORDER)
    if unknown_models:
        raise SystemExit(f"unknown models: {sorted(unknown_models)}")
    if unknown_methods:
        raise SystemExit(f"unknown methods: {sorted(unknown_methods)}")
    if unknown_margin_methods:
        raise SystemExit(f"unknown margin methods: {sorted(unknown_margin_methods)}")
    if "cfg" not in margin_methods:
        raise SystemExit("--margin-methods must include cfg")

    records = load_records(args.scores_root)
    text_weights = load_text_weights(args.scores_root)
    cells: dict[tuple[str, str, str], Cell] = {}
    for model in models:
        for method in methods:
            for metric in METRIC_ORDER:
                try:
                    cell = compute_cell(
                        records, model, method, metric, text_weights, args
                    )
                except ValueError as exc:
                    print(f"warning: {model}/{method}/{metric}: {exc}", file=sys.stderr)
                    continue
                cells[(model, method, metric)] = cell
                print(
                    f"{model:5s} {method:6s} {metric:3s} "
                    f"n={cell.n_prompts:4d}  {display_cell(cell)}"
                )

    margins: dict[tuple[str, str], BenchmarkMargin] = {}
    for model in models:
        for metric in METRIC_ORDER:
            available_methods = [
                method for method in margin_methods
                if (model, method, metric) in cells
            ]
            if not available_methods:
                print(
                    f"warning: {model}/{metric}: no methods for common margin",
                    file=sys.stderr,
                )
                continue
            try:
                margin = compute_benchmark_margin(
                    records, model, available_methods, metric, text_weights, args
                )
            except ValueError as exc:
                print(f"warning: {model}/{metric} margin: {exc}", file=sys.stderr)
                continue
            margins[(model, metric)] = margin
            print(
                f"{model:5s} {metric:3s} common {args.confidence * 100:g}% paired margin="
                f"±{format_number(metric, margin.margin)}"
            )

    geneval_category_margins: dict[tuple[str, str], BenchmarkMargin] = {}
    for model in models:
        available_methods = [
            method for method in margin_methods
            if (model, method, "ge") in cells
        ]
        for category in GENEVAL_CATEGORY_ORDER:
            try:
                margin = compute_geneval_category_margin(
                    records, model, available_methods, category, args
                )
            except ValueError as exc:
                print(
                    f"warning: {model}/geneval/{category} margin: {exc}",
                    file=sys.stderr,
                )
                continue
            geneval_category_margins[(model, category)] = margin
            print(
                f"{model:5s} geneval/{category:13s} common "
                f"{args.confidence * 100:g}% paired margin=±{margin.margin:.3f}"
            )

    warn_prompt_mismatches(cells, models, methods)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "main_table_ci.csv", cells, models, methods)
    write_markdown(args.out_dir / "main_table_ci.md", cells, models, methods)
    write_latex(args.out_dir / "main_table_ci_rows.tex", cells, models, methods)
    write_benchmark_margins(args.out_dir, margins, models, args.confidence)
    write_geneval_category_margins(
        args.out_dir,
        geneval_category_margins,
        margins,
        models,
        args.confidence,
    )
    metadata = {
        "bootstrap_replicates": args.bootstrap,
        "confidence": args.confidence,
        "seed": args.seed,
        "sampling_unit": "prompt",
        "interval": "percentile",
        "benchmark_margin_definition": (
            "confidence-level quantile of absolute centered paired-bootstrap "
            "errors for method-minus-CFG differences, pooled across guided methods"
        ),
        "margin_methods": margin_methods,
        "scores_root": str(args.scores_root.resolve()),
    }
    (args.out_dir / "bootstrap_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    print(f"\nwrote bootstrap results to {args.out_dir}")


if __name__ == "__main__":
    main()

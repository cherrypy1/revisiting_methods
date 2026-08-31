"""Create deterministic smoke-test prompt subsets for all benchmarks.

Smoke uses the same sampling helpers as the generators:
- GenEval: ``generation.diffusers_generate.stratified_sample``
- DPG: ``scripts.prompts.generate_dpg.select_prompt_files``
- OneIG: ``scripts.prompts.generate_oneig.select_rows_for_category``
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import shutil
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from generation.diffusers_generate import stratified_sample  # noqa: E402
from scripts.prompts.generate_dpg import select_prompt_files  # noqa: E402
from scripts.prompts.generate_oneig import (  # noqa: E402
    CATEGORY_TO_SHORT,
    select_rows_for_category,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--geneval-input",
        default=PROJECT_ROOT / "geneval-bench" / "prompts" / "evaluation_metadata.jsonl",
    )
    parser.add_argument(
        "--oneig-input-csv",
        default=PROJECT_ROOT / "OneIG-Benchmark" / "OneIG-Bench.csv",
    )
    parser.add_argument(
        "--dpg-input-csv",
        required=True,
        help="Full DPG-Bench CSV from ELLA/dpg_bench.",
    )
    parser.add_argument(
        "--dpg-input-prompts-dir",
        default=PROJECT_ROOT / "ELLA" / "dpg_bench" / "prompts",
    )
    parser.add_argument(
        "--output-root",
        default=PROJECT_ROOT / "prompts" / "smoke_test",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = reader.fieldnames
    if not fieldnames:
        raise SystemExit(f"empty csv: {path}")
    return fieldnames, rows


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def prepare_geneval(src: Path, dst: Path, seed: int) -> None:
    rows = read_jsonl(src)
    tags = sorted({row["tag"] for row in rows})
    chosen = stratified_sample(rows, len(tags), seed)
    write_jsonl(dst, chosen)
    print(f"[smoke geneval] {len(chosen)} prompts -> {dst}")


def prepare_oneig(src: Path, dst: Path, seed: int) -> None:
    fieldnames, rows = read_csv(src)
    required = {"category", "id"}
    missing_columns = sorted(required - set(fieldnames))
    if missing_columns:
        raise SystemExit(f"OneIG csv missing columns {missing_columns}: {src}")

    chosen = []
    for category in CATEGORY_TO_SHORT:
        sub = select_rows_for_category(rows, category, 1, seed)
        if len(sub) < 1:
            raise SystemExit(f"missing OneIG category in {src}: {category}")
        chosen.extend(sub)

    write_csv(dst, fieldnames, chosen)
    print(f"[smoke oneig] {len(chosen)} rows -> {dst}")


def first_existing_prompt(prompts_dir: Path, item_id: str) -> Path | None:
    candidates = [prompts_dir / f"{item_id}.txt"]
    try:
        candidates.append(prompts_dir / f"{int(float(item_id))}.txt")
    except ValueError:
        pass
    for path in candidates:
        if path.is_file():
            return path
    return None


def prepare_dpg(src_csv: Path, src_prompts: Path, out_csv: Path, out_prompts: Path, seed: int) -> None:
    fieldnames, rows = read_csv(src_csv)
    required = {"item_id", "category_broad"}
    missing_columns = sorted(required - set(fieldnames))
    if missing_columns:
        raise SystemExit(f"DPG csv missing columns {missing_columns}: {src_csv}")

    by_item: dict[str, list[dict[str, str]]] = collections.defaultdict(list)
    by_category: dict[str, list[str]] = collections.defaultdict(list)
    seen_by_category: dict[str, set[str]] = collections.defaultdict(set)
    item_prompt: dict[str, Path] = {}

    for row in rows:
        item_id = str(row["item_id"])
        category = row.get("category_broad", "")
        by_item[item_id].append(row)
        if category and item_id not in seen_by_category[category]:
            by_category[category].append(item_id)
            seen_by_category[category].add(item_id)

    for item_id in by_item:
        prompt = first_existing_prompt(src_prompts, item_id)
        if prompt is not None:
            item_prompt[item_id] = prompt

    chosen_ids: list[str] = []
    chosen_set: set[str] = set()
    for category in sorted(by_category):
        candidates = [
            item_prompt[item_id]
            for item_id in by_category[category]
            if item_id in item_prompt
        ]
        if not candidates:
            raise SystemExit(f"missing DPG prompt txt files for category: {category}")
        selected = select_prompt_files(candidates, 1, seed)
        item_id = next(item for item, path in item_prompt.items() if path == selected[0])
        if item_id in chosen_set:
            continue
        chosen_ids.append(item_id)
        chosen_set.add(item_id)

    out_prompts.mkdir(parents=True, exist_ok=True)
    for old_file in out_prompts.glob("*.txt"):
        old_file.unlink()
    for item_id in chosen_ids:
        shutil.copy2(item_prompt[item_id], out_prompts / f"{item_id}.txt")

    chosen_rows = [row for item_id in chosen_ids for row in by_item[item_id]]
    write_csv(out_csv, fieldnames, chosen_rows)
    print(f"[smoke dpg] {len(chosen_ids)} item_ids -> {out_prompts}")
    print(f"[smoke dpg] {len(chosen_rows)} csv rows -> {out_csv}")


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)

    prepare_geneval(Path(args.geneval_input), output_root / "geneval.jsonl", args.seed)
    prepare_oneig(Path(args.oneig_input_csv), output_root / "oneig.csv", args.seed)
    prepare_dpg(
        Path(args.dpg_input_csv),
        Path(args.dpg_input_prompts_dir),
        output_root / "dpg" / "dpg_bench.csv",
        output_root / "dpg" / "prompts",
        args.seed,
    )


if __name__ == "__main__":
    main()

"""Generate and score 27 separate FLUX pipelines on the frozen 100 DPG prompts."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import shlex
import subprocess
import uuid
from pathlib import Path

from sana_dpg100 import (
    IMAGE_SIZE, PREVIEW_SIZE, _check_source, _read_manifest, _save_image,
    _valid_image, _valid_score, _write_json,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "black-forest-labs/FLUX.2-klein-base-4B"
CONFIGS = {method: method for method in
           ("cfg", "cfgpp", "cfg0s", "apg", "tcfg", "pag", "sag", "seg", "oseg")}
CONFIGS["seg"] = "seg_sigma10"
VARIANTS = {"current": 1.0, "minus25": 0.75, "plus25": 1.25}


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pipeline_for(method):
    from cfgbench.models.diffusers_adapter import load_config

    path = REPO_ROOT / "configs" / "flux2_klein_base" / f"{CONFIGS[method]}.yaml"
    pipeline, _ = load_config(str(path))
    if pipeline != f"pipelines.flux2_klein_base.{method}":
        raise ValueError(f"expected the separate {method} pipeline, got {pipeline!r}")
    return pipeline


def class_for(method):
    from cfgbench.models.diffusers_adapter import FLUX2_CLASS_NAMES

    return FLUX2_CLASS_NAMES.get(method, "Flux2KleinPipeline")


def settings_for(method, variant):
    from cfgbench.models.diffusers_adapter import load_config

    path = REPO_ROOT / "configs" / "flux2_klein_base" / f"{CONFIGS[method]}.yaml"
    _, params = load_config(str(path))
    params["guidance_scale"] = round(params["guidance_scale"] * VARIANTS[variant], 4)
    params.update(height=1024, width=1024, max_sequence_length=512)
    tree = ast.parse((REPO_ROOT / "pipelines" / "flux2_klein_base" / f"{method}.py").read_text())
    cls = next(node for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name == class_for(method))
    call = next(node for node in cls.body
                if isinstance(node, ast.FunctionDef) and node.name == "__call__")
    accepted = {arg.arg for arg in call.args.args + call.args.kwonlyargs}
    if set(params) - accepted:
        raise ValueError(f"unsupported {method} parameters: {sorted(set(params) - accepted)}")
    return params


def build_plan(manifest_path, model_path):
    manifest = _read_manifest(manifest_path)
    root = REPO_ROOT / "pipelines" / "flux2_klein_base"
    files = [root / f"{method}.py" for method in CONFIGS]
    files += [REPO_ROOT / "cfgbench" / name for name in (
        "models/diffusers_adapter.py", "models/base.py", "models/registry.py",
        "benchmarks/dpg.py", "benchmarks/dpg_runner.py", "benchmarks/_util.py",
        "benchmarks/base.py",
    )]
    files += [Path(__file__), Path(__file__).with_suffix(".sbatch"),
              Path(__file__).with_name("sana_dpg100.py"),
              Path(__file__).with_name("sana_ofat.py"),
              Path(__file__).with_name("sana_ofat_prompts.py")]
    files += [REPO_ROOT / "configs" / "flux2_klein_base" / f"{name}.yaml"
              for name in CONFIGS.values()]
    return {"model_id": MODEL_ID, "model_path": str(Path(model_path).expanduser().absolute()),
            "torch_dtype": "float16", "seed": 0,
            "prompt_manifest_sha256": _digest(manifest_path),
            "prompt_ids": [row["id"] for row in manifest["prompts"]],
            "source_sha256": {str(path.relative_to(REPO_ROOT)): _digest(path) for path in files},
            "runs": [{"method": method, "variant": variant,
                      "pipeline": pipeline_for(method),
                      "settings": settings_for(method, variant)}
                     for method in CONFIGS for variant in VARIANTS]}


def read_plan(manifest_path, plan_path):
    plan = json.loads(Path(plan_path).read_text())
    if plan != build_plan(manifest_path, plan["model_path"]):
        raise ValueError("FLUX code, configs or DPG prompts differ from the frozen experiment")
    return plan


def preflight(manifest, plan):
    from cfgbench.benchmarks.dpg_runner import find_model

    _check_source(manifest)
    find_model()
    model = Path(plan["model_path"])
    if not (model / "model_index.json").is_file():
        raise FileNotFoundError(f"FLUX checkpoint not found: {model}")
    if json.loads((model / "model_index.json").read_text())["_class_name"] != "Flux2KleinPipeline":
        raise ValueError("expected a FLUX.2 Klein checkpoint")
    for component in ("transformer", "text_encoder", "vae", "scheduler", "tokenizer"):
        if not (model / component).is_dir():
            raise FileNotFoundError(f"missing FLUX component: {component}")
    for component in ("transformer", "text_encoder", "vae"):
        if (not (model / component / "config.json").is_file()
                or not list((model / component).glob("*.safetensors"))):
            raise FileNotFoundError(f"missing FLUX config or weights: {component}")
        for index in (model / component).glob("*.index.json"):
            for filename in set(json.loads(index.read_text())["weight_map"].values()):
                if not (model / component / filename).is_file():
                    raise FileNotFoundError(f"missing FLUX weight shard: {component}/{filename}")
    weights = list(model.rglob("*.safetensors"))
    if not weights or any(not path.is_file() or path.stat().st_size == 0 for path in weights):
        raise FileNotFoundError("FLUX checkpoint has missing or empty weights")


def run(method, variant, manifest_path, plan_path, output_root):
    from PIL import Image
    from cfgbench.benchmarks.base import GenItem, PromptSpec
    from cfgbench.benchmarks.dpg import DPGAdapter
    from cfgbench.models.registry import get_model

    manifest = _read_manifest(manifest_path)
    plan = read_plan(manifest_path, plan_path)
    preflight(manifest, plan)
    entry = next(row for row in plan["runs"]
                 if row["method"] == method and row["variant"] == variant)
    settings = entry["settings"]
    output = Path(output_root) / method / variant
    config = {**entry, "model_id": MODEL_ID, "model_path": plan["model_path"],
              "torch_dtype": plan["torch_dtype"], "seed": plan["seed"],
              "plan_sha256": _digest(plan_path),
              "prompt_manifest_sha256": plan["prompt_manifest_sha256"],
              "prompt_ids": plan["prompt_ids"]}
    config_path = output / "run.json"
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise ValueError(f"existing FLUX run differs: {config_path}")
    else:
        _write_json(config_path, config)

    missing = [row for row in manifest["prompts"]
               if not _valid_image(output / "images" / f"{row['id']}.png", IMAGE_SIZE)]
    if missing:
        (output / "summary.json").unlink(missing_ok=True)
        for row in missing:
            (output / "scores" / f"{row['id']}.json").unlink(missing_ok=True)
            (output / "preview" / f"{row['id']}.jpg").unlink(missing_ok=True)
        handle = get_model("flux2_klein_base").load({
            "pipeline": entry["pipeline"], "pretrained": plan["model_path"],
            "generation_params": settings,
        })
        try:
            actual_class = type(handle.pipe).__name__
            if actual_class != class_for(method):
                raise RuntimeError(f"wrong FLUX pipeline loaded: {actual_class}")
            print(f"{method}/{variant}: loaded {actual_class}", flush=True)
            for index, row in enumerate(missing, start=1):
                image = handle.generate(row["text"], seed=plan["seed"], n=1)[0].convert("RGB")
                if image.size != IMAGE_SIZE:
                    raise ValueError(f"unexpected FLUX image size: {image.size}")
                _save_image(image, output / "images" / f"{row['id']}.png", "PNG")
                print(f"{method}/{variant}: generated {index}/{len(missing)} {row['id']}",
                      flush=True)
        finally:
            handle.close()
            del handle

    for row in manifest["prompts"]:
        source = output / "images" / f"{row['id']}.png"
        if not _valid_image(source, IMAGE_SIZE):
            raise RuntimeError(f"generation incomplete: {source}")
        preview = output / "preview" / f"{row['id']}.jpg"
        if not _valid_image(preview, PREVIEW_SIZE):
            with Image.open(source) as image:
                reduced = image.convert("RGB").resize(PREVIEW_SIZE, Image.Resampling.LANCZOS)
                _save_image(reduced, preview, "JPEG")
    print(f"{method}/{variant}: 100 PNG verified; starting DPG validation", flush=True)

    benchmark = DPGAdapter()
    pending = []
    for row in manifest["prompts"]:
        score_path = output / "scores" / f"{row['id']}.json"
        if not _valid_score(score_path):
            pending.append(GenItem(row["id"], PromptSpec(row["id"], row["text"], "dpg"),
                                   output / "images" / f"{row['id']}.png", score_path, 0))
    if pending:
        (output / "summary.json").unlink(missing_ok=True)
        attempt = os.environ.get("SLURM_JOB_ID", str(os.getpid()))
        workdir = output / "evalwork" / f"{attempt}-{uuid.uuid4().hex}"
        scored = benchmark.evaluate(pending, workdir)
        for item in pending:
            score = scored.get(item.item_id, {}).get("dpg")
            if type(score) in (int, float) and math.isfinite(score) and 0 <= score <= 1:
                _write_json(item.sidecar_path, {"id": item.prompt.id, "dpg": score})

    metrics = {}
    for row in manifest["prompts"]:
        path = output / "scores" / f"{row['id']}.json"
        if not _valid_score(path):
            raise RuntimeError(f"DPG validation incomplete: {path}")
        metrics[row["id"]] = {"dpg": json.loads(path.read_text())["dpg"]}
    summary = benchmark.summarize(metrics, [
        PromptSpec(row["id"], row["text"], "dpg") for row in manifest["prompts"]
    ])
    if summary["n"] != 100:
        raise RuntimeError(f"unexpected DPG score count: {summary['n']}")
    _write_json(output / "summary.json", {**summary, **config})
    print(f"{method}/{variant}: DPG={summary['overall']['dpg_x100']:.2f}, n=100", flush=True)


def submit(manifest_path, plan_path, output_root, dry_run=False, methods=None):
    manifest_path = Path(manifest_path).expanduser().resolve()
    plan_path = Path(plan_path).expanduser().resolve()
    plan = read_plan(manifest_path, plan_path)
    preflight(_read_manifest(manifest_path), plan)
    output_root = Path(output_root).expanduser().resolve()
    jobs_path = output_root / "jobs.json"
    identity = {"plan_sha256": _digest(plan_path),
                "prompt_manifest_sha256": plan["prompt_manifest_sha256"]}
    index = (json.loads(jobs_path.read_text()) if jobs_path.exists() else {**identity, "jobs": []})
    if any(index.get(key) != value for key, value in identity.items()):
        raise ValueError("existing jobs index uses a different FLUX experiment")
    expected = {(row["method"], row["variant"]): row for row in plan["runs"]}
    recorded = {(row["method"], row["variant"]) for row in index["jobs"]}
    if len(recorded) != len(index["jobs"]):
        raise ValueError("duplicate FLUX configuration in jobs index")
    for row in index["jobs"]:
        entry = expected.get((row["method"], row["variant"]))
        if (entry is None or row["settings"] != entry["settings"]
                or row.get("pipeline") != entry["pipeline"] or not str(row["job_id"]).isdigit()):
            raise ValueError("existing FLUX jobs use different settings")

    for entry in plan["runs"]:
        method, variant = entry["method"], entry["variant"]
        if methods is not None and method not in methods:
            continue
        if (method, variant) in recorded:
            print(f"already submitted: {method}/{variant}", flush=True)
            continue
        name = f"flux-ind-dpg-{method}-{variant}"
        export = (f"ALL,FLUX_DPG_CODE={REPO_ROOT},FLUX_DPG_MANIFEST={manifest_path},FLUX_DPG_PLAN={plan_path},"
                  f"FLUX_DPG_OUTPUT={output_root}")
        command = ["sbatch", "--parsable", f"--job-name={name}", f"--chdir={REPO_ROOT}",
                   f"--output={output_root / 'logs' / (name + '-%j.out')}",
                   f"--export={export}", str(Path(__file__).with_suffix(".sbatch")), method, variant]
        if dry_run:
            print(shlex.join(command), flush=True)
            continue
        (output_root / "logs").mkdir(parents=True, exist_ok=True)
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        job_id = result.stdout.strip().split(";", 1)[0]
        if not job_id.isdigit():
            raise RuntimeError(f"unrecognized sbatch output: {result.stdout!r}")
        index["jobs"].append({**entry, "job_id": job_id})
        _write_json(jobs_path, index)
        print(f"submitted {method}/{variant}: {job_id}", flush=True)


def status(manifest_path, plan_path, output_root, strict=False, methods=None):
    plan = read_plan(manifest_path, plan_path)
    root = Path(output_root)
    totals = [0, 0, 0, 0]
    entries = [row for row in plan["runs"] if methods is None or row["method"] in methods]
    for entry in entries:
        output = root / entry["method"] / entry["variant"]
        counts = [sum(check(output / directory / f"{pid}{suffix}") for pid in plan["prompt_ids"])
                  for directory, suffix, check in (
                      ("images", ".png", lambda path: _valid_image(path, IMAGE_SIZE)),
                      ("preview", ".jpg", lambda path: _valid_image(path, PREVIEW_SIZE)),
                      ("scores", ".json", _valid_score))]
        summary_path = output / "summary.json"
        summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
        done = (counts == [100, 100, 100] and summary.get("n") == 100
                and summary.get("plan_sha256") == _digest(plan_path)
                and summary.get("pipeline") == entry["pipeline"]
                and summary.get("settings") == entry["settings"])
        for index, count in enumerate([*counts, int(done)]):
            totals[index] += count
        print(f"{entry['method']}/{entry['variant']}: png={counts[0]}/100 "
              f"jpeg={counts[1]}/100 dpg={counts[2]}/100 complete={done}")
    total_images = len(entries) * 100
    print(f"total: png={totals[0]}/{total_images} jpeg={totals[1]}/{total_images} "
          f"dpg={totals[2]}/{total_images} complete={totals[3]}/{len(entries)}")
    if strict and totals != [total_images, total_images, total_images, len(entries)]:
        raise SystemExit(1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("freeze", "run", "submit", "status"):
        command = sub.add_parser(name)
        command.add_argument("--manifest", required=True)
        command.add_argument("--plan", required=True)
        if name == "freeze":
            command.add_argument("--model-path", required=True)
        else:
            command.add_argument("--output-root", required=True)
        if name == "run":
            command.add_argument("--method", required=True, choices=tuple(CONFIGS))
            command.add_argument("--variant", required=True, choices=tuple(VARIANTS))
        if name == "submit":
            command.add_argument("--dry-run", action="store_true")
        if name in ("submit", "status"):
            command.add_argument("--methods", nargs="+", choices=tuple(CONFIGS))
        if name == "status":
            command.add_argument("--strict", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "freeze":
        plan = build_plan(args.manifest, args.model_path)
        target = Path(args.plan)
        if target.exists() and json.loads(target.read_text()) != plan:
            raise ValueError("existing FLUX plan differs; choose a new experiment directory")
        _write_json(target, plan)
        print(f"frozen {len(plan['runs'])} configurations on 100 DPG prompts -> {target}")
    elif args.command == "run":
        run(args.method, args.variant, args.manifest, args.plan, args.output_root)
    elif args.command == "submit":
        submit(args.manifest, args.plan, args.output_root, args.dry_run, args.methods)
    else:
        status(args.manifest, args.plan, args.output_root, args.strict, args.methods)


if __name__ == "__main__":
    main()

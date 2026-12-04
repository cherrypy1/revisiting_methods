"""Generate and score one SANA method/scale on the same 100 DPG prompts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shlex
import subprocess
import uuid
from pathlib import Path

from sana_ofat import BASELINE


VARIANTS = {"current": 1.0, "minus30": 0.7, "plus30": 1.3}
IMAGE_SIZE = (1024, 1024)
PREVIEW_SIZE = (512, 512)


def settings_for(method, variant):
    scale, params = BASELINE[method]
    params = dict(params)
    factor = VARIANTS[variant]
    if method == "cfgpp":
        params["cfgpp_w"] = round(params["cfgpp_w"] * factor, 2)
    else:
        scale = round(scale * factor, 2)
    return {"guidance_scale": scale, "params": params}


def _source_hash(files):
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def select_prompts(directory, revision, csv_hash):
    files = sorted(Path(directory).glob("*.txt"))
    if len(files) != 1065:
        raise ValueError(f"expected 1065 DPG prompts, found {len(files)}")
    selected = random.Random(0).sample(files, 100)
    prompts = []
    for path in selected:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", path.stem):
            raise ValueError(f"unsafe DPG prompt id: {path.stem}")
        text = path.read_text().strip()
        if not text:
            raise ValueError(f"empty DPG prompt: {path}")
        prompts.append({"id": path.stem, "text": text})
    if len({row["id"] for row in prompts}) != 100:
        raise ValueError("DPG prompt ids are not unique")
    return {"benchmark": "dpg", "source_revision": revision,
            "source_sha256": _source_hash(files), "csv_sha256": csv_hash,
            "selection_seed": 0, "prompts": prompts}


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def _read_manifest(path):
    manifest = json.loads(Path(path).read_text())
    prompts = manifest.get("prompts")
    if (manifest.get("benchmark") != "dpg" or manifest.get("selection_seed") != 0
            or not isinstance(prompts, list) or len(prompts) != 100
            or len({row["id"] for row in prompts}) != 100):
        raise ValueError("invalid DPG prompt manifest")
    for row in prompts:
        if (not re.fullmatch(r"[A-Za-z0-9_-]+", row["id"])
                or not isinstance(row["text"], str) or not row["text"].strip()):
            raise ValueError(f"invalid DPG prompt: {row}")
    return manifest


def _valid_image(path, size):
    from PIL import Image

    if not path.is_file():
        return False
    try:
        with Image.open(path) as image:
            if image.size != size:
                return False
            image.verify()
        return True
    except (OSError, ValueError):
        return False


def _save_image(image, path, fmt):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    if fmt == "JPEG":
        image.save(temporary, format=fmt, quality=85, optimize=True)
    else:
        image.save(temporary, format=fmt)
    os.replace(temporary, path)


def _valid_score(path):
    try:
        data = json.loads(path.read_text())
        score = data["dpg"]
        return (data["id"] == path.stem and type(score) in (int, float)
                and math.isfinite(score) and 0 <= score <= 1)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _check_source(manifest):
    root = Path(os.environ.get("DPG_ROOT", Path.home() / "ELLA"))
    directory = Path(os.environ.get("DPG_PROMPTS", root / "dpg_bench" / "prompts"))
    files = sorted(directory.glob("*.txt"))
    if _source_hash(files) != manifest["source_sha256"]:
        raise ValueError("cluster DPG prompts differ from the frozen selection source")
    csv = root / "dpg_bench" / "dpg_bench.csv"
    if hashlib.sha256(csv.read_bytes()).hexdigest() != manifest["csv_sha256"]:
        raise ValueError("cluster DPG scoring CSV differs from the manifest")
    for row in manifest["prompts"]:
        if (directory / f"{row['id']}.txt").read_text().strip() != row["text"]:
            raise ValueError(f"DPG prompt text changed: {row['id']}")


def run(method, variant, manifest_path, model_path, output_root, settings_override=None):
    from PIL import Image
    from cfgbench.benchmarks.base import GenItem, PromptSpec
    from cfgbench.benchmarks.dpg import DPGAdapter
    from cfgbench.benchmarks.dpg_runner import find_model
    from cfgbench.config import method_config_path
    from cfgbench.models.registry import get_model

    manifest_path = Path(manifest_path)
    manifest = _read_manifest(manifest_path)
    _check_source(manifest)
    find_model()
    model_path = Path(model_path).expanduser().resolve()
    if not (model_path / "model_index.json").is_file():
        raise FileNotFoundError(f"SANA checkpoint not found: {model_path}")
    os.environ["SANA_PATH"] = str(model_path)

    settings = settings_override if settings_override is not None else settings_for(method, variant)
    output = Path(output_root) / method / variant
    run_config = {"method": method, "variant": variant,
                  "model_path": str(model_path), "seed": 0, "steps": 20,
                  "height": 1024, "width": 1024,
                  "use_resolution_binning": True, "settings": settings,
                  "prompt_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                  "prompt_ids": [row["id"] for row in manifest["prompts"]]}
    config_path = output / "run.json"
    if config_path.exists():
        if json.loads(config_path.read_text()) != run_config:
            raise ValueError(f"existing SANA run differs: {config_path}")
    else:
        _write_json(config_path, run_config)

    missing = [row for row in manifest["prompts"]
               if not _valid_image(output / "images" / f"{row['id']}.png", IMAGE_SIZE)]
    if missing:
        config = method_config_path("sana", method)
        if config is None:
            raise FileNotFoundError(f"missing SANA config: {method}")
        handle = get_model("sana").load(config)
        try:
            handle.pipe.transformer.p = dict(settings["params"])
            for index, row in enumerate(missing, start=1):
                image = handle.generate(
                    row["text"], seed=0, n=1, height=1024, width=1024,
                    num_inference_steps=20, guidance_scale=settings["guidance_scale"],
                    use_resolution_binning=True,
                )[0].convert("RGB")
                if image.size != IMAGE_SIZE:
                    raise ValueError(f"unexpected SANA image size: {image.size}")
                target = output / "images" / f"{row['id']}.png"
                (output / "scores" / f"{row['id']}.json").unlink(missing_ok=True)
                (output / "preview" / f"{row['id']}.jpg").unlink(missing_ok=True)
                _save_image(image, target, "PNG")
                print(f"{method}/{variant}: generated {index}/{len(missing)} {row['id']}",
                      flush=True)
        finally:
            handle.close()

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
            prompt = PromptSpec(row["id"], row["text"], "dpg")
            pending.append(GenItem(row["id"], prompt,
                                   output / "images" / f"{row['id']}.png",
                                   score_path, 0))
    if pending:
        attempt = os.environ.get("SLURM_JOB_ID", str(os.getpid()))
        workdir = output / "evalwork" / f"{attempt}-{uuid.uuid4().hex}"
        scored = benchmark.evaluate(pending, workdir)
        for item in pending:
            metric = scored.get(item.item_id, {})
            score = metric.get("dpg")
            if isinstance(score, (int, float)) and math.isfinite(score) and 0 <= score <= 1:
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
    _write_json(output / "summary.json", {**summary, "method": method,
               "variant": variant, "settings": settings})
    print(f"{method}/{variant}: DPG={summary['overall']['dpg_x100']:.2f}, n=100",
          flush=True)


def submit_jobs(manifest_path, model_path, output_root, dry_run=False):
    manifest_path = Path(manifest_path).expanduser().resolve()
    _check_source(_read_manifest(manifest_path))
    model_path = Path(model_path).expanduser().resolve()
    if not (model_path / "model_index.json").is_file():
        raise FileNotFoundError(f"SANA checkpoint not found: {model_path}")
    output_root = Path(output_root).expanduser().resolve()
    jobs_path = output_root / "jobs.json"
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    index = (json.loads(jobs_path.read_text()) if jobs_path.exists()
             else {"prompt_manifest_sha256": manifest_hash, "jobs": []})
    if index["prompt_manifest_sha256"] != manifest_hash:
        raise ValueError(f"existing jobs index uses different DPG prompts: {jobs_path}")
    recorded = {(row["method"], row["variant"]) for row in index["jobs"]}
    if len(recorded) != len(index["jobs"]):
        raise ValueError(f"duplicate entries in jobs index: {jobs_path}")

    script = Path(__file__).with_suffix(".sbatch")
    for method in BASELINE:
        for variant in VARIANTS:
            if (method, variant) in recorded:
                print(f"already submitted: {method}/{variant}", flush=True)
                continue
            name = f"sana-dpg-{method}-{variant}"
            export = (f"ALL,SANA_PATH={model_path},SANA_DPG_MANIFEST={manifest_path},"
                      f"SANA_DPG_OUTPUT={output_root}")
            command = ["sbatch", "--parsable", f"--job-name={name}",
                       f"--output={output_root / 'logs' / (name + '-%j.out')}",
                       f"--export={export}", str(script), method, variant]
            if dry_run:
                print(shlex.join(command), flush=True)
                continue
            (output_root / "logs").mkdir(parents=True, exist_ok=True)
            result = subprocess.run(command, check=True, capture_output=True, text=True)
            job_id = result.stdout.strip().split(";", 1)[0]
            if not job_id.isdigit():
                raise RuntimeError(f"unrecognized sbatch output: {result.stdout!r}")
            index["jobs"].append({"method": method, "variant": variant,
                                  "job_id": job_id})
            _write_json(jobs_path, index)
            print(f"submitted {method}/{variant}: {job_id}", flush=True)


def status(manifest_path, output_root, strict=False):
    manifest_path = Path(manifest_path)
    manifest = _read_manifest(manifest_path)
    root = Path(output_root)
    index = json.loads((root / "jobs.json").read_text())
    expected_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if index["prompt_manifest_sha256"] != expected_hash:
        raise ValueError("jobs index uses a different prompt manifest")
    jobs = {(row["method"], row["variant"]): row["job_id"]
            for row in index["jobs"]}
    if len(jobs) != len(index["jobs"]):
        raise ValueError("duplicate method/variant in jobs index")

    generated = previews = evaluated = complete = 0
    for method in BASELINE:
        for variant in VARIANTS:
            output = root / method / variant
            ids = [row["id"] for row in manifest["prompts"]]
            config_path = output / "run.json"
            config = json.loads(config_path.read_text()) if config_path.is_file() else None
            valid_config = bool(config) and (
                config.get("settings") == settings_for(method, variant)
                and config.get("prompt_ids") == ids
                and config.get("prompt_manifest_sha256") == expected_hash
            )
            images = sum(_valid_image(output / "images" / f"{pid}.png", IMAGE_SIZE)
                         for pid in ids)
            reduced = sum(_valid_image(output / "preview" / f"{pid}.jpg", PREVIEW_SIZE)
                          for pid in ids)
            scores = sum(_valid_score(output / "scores" / f"{pid}.json")
                         for pid in ids)
            summary_path = output / "summary.json"
            summary = json.loads(summary_path.read_text()) if summary_path.is_file() else None
            done = (valid_config and images == 100 and reduced == 100 and scores == 100
                    and bool(summary) and summary.get("n") == 100)
            generated += images
            previews += reduced
            evaluated += scores
            complete += bool(done)
            print(f"{method}/{variant}: job={jobs.get((method, variant), '?')} "
                  f"png={images}/100 jpeg={reduced}/100 dpg={scores}/100 "
                  f"complete={bool(done)}")
    print(f"total: jobs={len(jobs)}/27 png={generated}/2700 "
          f"jpeg={previews}/2700 "
          f"dpg={evaluated}/2700 complete={complete}/27")
    if strict and (len(jobs) != 27 or generated != 2700
                   or previews != 2700 or evaluated != 2700 or complete != 27):
        raise SystemExit(1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    select = sub.add_parser("select")
    select.add_argument("--prompts-dir", required=True)
    select.add_argument("--manifest", required=True)
    select.add_argument("--source-revision", required=True)
    select.add_argument("--csv-sha256", required=True)
    task = sub.add_parser("run")
    task.add_argument("--method", required=True, choices=tuple(BASELINE))
    task.add_argument("--variant", required=True, choices=tuple(VARIANTS))
    task.add_argument("--manifest", required=True)
    task.add_argument("--model-path", required=True)
    task.add_argument("--output-root", required=True)
    launch = sub.add_parser("submit")
    launch.add_argument("--manifest", required=True)
    launch.add_argument("--model-path", required=True)
    launch.add_argument("--output-root", required=True)
    launch.add_argument("--dry-run", action="store_true")
    inspect = sub.add_parser("status")
    inspect.add_argument("--manifest", required=True)
    inspect.add_argument("--output-root", required=True)
    inspect.add_argument("--strict", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "select":
        if not re.fullmatch(r"[0-9a-f]{64}", args.csv_sha256):
            parser.error("--csv-sha256 must be a SHA-256 digest")
        manifest = select_prompts(args.prompts_dir, args.source_revision, args.csv_sha256)
        _write_json(Path(args.manifest), manifest)
        print(f"selected {len(manifest['prompts'])} DPG prompts -> {args.manifest}")
    elif args.command == "run":
        run(args.method, args.variant, args.manifest, args.model_path, args.output_root)
    elif args.command == "submit":
        submit_jobs(args.manifest, args.model_path, args.output_root, args.dry_run)
    else:
        status(args.manifest, args.output_root, args.strict)


if __name__ == "__main__":
    main()

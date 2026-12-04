"""Four SANA PAG configurations on the frozen 100 DPG prompts."""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import subprocess
from pathlib import Path

from sana_dpg100 import (
    IMAGE_SIZE, PREVIEW_SIZE, _check_source, _read_manifest,
    _valid_image, _valid_score, _write_json, run,
)


RUNS = {
    "cfg3_pag1": {"guidance_scale": 3.0,
                  "params": {"ptb_scale": 1.0, "applied_layers": [8]}},
    "cfg3p5_pag1": {"guidance_scale": 3.5,
                    "params": {"ptb_scale": 1.0, "applied_layers": [8]}},
    "cfg3p5_pag0p5": {"guidance_scale": 3.5,
                      "params": {"ptb_scale": 0.5, "applied_layers": [8]}},
    "cfg4_pag0p5": {"guidance_scale": 4.0,
                    "params": {"ptb_scale": 0.5, "applied_layers": [8]}},
}


def submit(manifest_path, model_path, output_root, dry_run=False):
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
        raise ValueError("existing jobs index uses a different prompt manifest")
    recorded = {row["variant"] for row in index["jobs"]}
    if len(recorded) != len(index["jobs"]):
        raise ValueError("duplicate PAG variant in jobs index")
    for row in index["jobs"]:
        if (row["method"] != "pag" or row["variant"] not in RUNS
                or row["settings"] != RUNS[row["variant"]]):
            raise ValueError("existing PAG jobs use different settings")

    script = Path(__file__).with_suffix(".sbatch")
    for variant, settings in RUNS.items():
        if variant in recorded:
            print(f"already submitted: pag/{variant}", flush=True)
            continue
        name = f"sana-pagdpg-{variant}"
        export = (f"ALL,SANA_PATH={model_path},SANA_DPG_MANIFEST={manifest_path},"
                  f"SANA_DPG_OUTPUT={output_root}")
        command = ["sbatch", "--parsable", f"--job-name={name}",
                   f"--output={output_root / 'logs' / (name + '-%j.out')}",
                   f"--export={export}", str(script), variant]
        if dry_run:
            print(shlex.join(command), flush=True)
            continue
        (output_root / "logs").mkdir(parents=True, exist_ok=True)
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        job_id = result.stdout.strip().split(";", 1)[0]
        if not job_id.isdigit():
            raise RuntimeError(f"unrecognized sbatch output: {result.stdout!r}")
        index["jobs"].append({"method": "pag", "variant": variant,
                              "job_id": job_id, "settings": settings})
        _write_json(jobs_path, index)
        print(f"submitted pag/{variant}: {job_id}", flush=True)


def status(manifest_path, output_root):
    manifest_path = Path(manifest_path)
    manifest = _read_manifest(manifest_path)
    digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    ids = [row["id"] for row in manifest["prompts"]]
    root = Path(output_root)
    for variant, settings in RUNS.items():
        output = root / "pag" / variant
        config_path = output / "run.json"
        config = json.loads(config_path.read_text()) if config_path.is_file() else {}
        valid_config = (config.get("settings") == settings
                        and config.get("prompt_ids") == ids
                        and config.get("prompt_manifest_sha256") == digest)
        images = sum(_valid_image(output / "images" / f"{pid}.png", IMAGE_SIZE)
                     for pid in ids)
        previews = sum(_valid_image(output / "preview" / f"{pid}.jpg", PREVIEW_SIZE)
                       for pid in ids)
        scores = sum(_valid_score(output / "scores" / f"{pid}.json") for pid in ids)
        summary_path = output / "summary.json"
        summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
        done = (valid_config and images == previews == scores == 100
                and summary.get("n") == 100 and summary.get("settings") == settings)
        print(f"pag/{variant}: png={images}/100 jpeg={previews}/100 "
              f"dpg={scores}/100 complete={done}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "submit", "status"):
        command = sub.add_parser(name)
        command.add_argument("--manifest", required=True)
        command.add_argument("--output-root", required=True)
        if name != "status":
            command.add_argument("--model-path", required=True)
        if name == "run":
            command.add_argument("--variant", required=True, choices=tuple(RUNS))
        if name == "submit":
            command.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "submit":
        submit(args.manifest, args.model_path, args.output_root, args.dry_run)
    elif args.command == "run":
        run("pag", args.variant, args.manifest, args.model_path, args.output_root,
            settings_override=RUNS[args.variant])
    else:
        status(args.manifest, args.output_root)


if __name__ == "__main__":
    main()

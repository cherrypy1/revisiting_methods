"""Follow-up DPG runs on the frozen SANA 100-prompt subset."""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import subprocess
from pathlib import Path

from sana_dpg100 import _check_source, _read_manifest, _write_json, run


RUNS = {
    ("cfgpp", "w_plus20"): {"guidance_scale": 4.5,
                             "params": {"cfgpp_w": 1.092}},
    ("cfg0s", "minus30"): {"guidance_scale": 3.15,
                            "params": {"use_zero_init": True, "zero_steps": 1}},
    ("cfg0s", "current"): {"guidance_scale": 4.5,
                            "params": {"use_zero_init": True, "zero_steps": 1}},
    ("cfg0s", "plus30"): {"guidance_scale": 5.85,
                           "params": {"use_zero_init": True, "zero_steps": 1}},
    ("tcfg", "plus20"): {"guidance_scale": 9.36,
                          "params": {"tcfg_rank": 1}},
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
    recorded = {(row["method"], row["variant"]) for row in index["jobs"]}
    if len(recorded) != len(index["jobs"]):
        raise ValueError("duplicate method/variant in jobs index")

    script = Path(__file__).with_suffix(".sbatch")
    for method, variant in RUNS:
        if (method, variant) in recorded:
            print(f"already submitted: {method}/{variant}", flush=True)
            continue
        name = f"sana-dpg2-{method}-{variant}"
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
                              "job_id": job_id, "settings": RUNS[(method, variant)]})
        _write_json(jobs_path, index)
        print(f"submitted {method}/{variant}: {job_id}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    worker = sub.add_parser("run")
    worker.add_argument("--method", required=True)
    worker.add_argument("--variant", required=True)
    launch = sub.add_parser("submit")
    launch.add_argument("--dry-run", action="store_true")
    for command in (worker, launch):
        command.add_argument("--manifest", required=True)
        command.add_argument("--model-path", required=True)
        command.add_argument("--output-root", required=True)
    args = parser.parse_args(argv)
    if args.command == "submit":
        submit(args.manifest, args.model_path, args.output_root, args.dry_run)
    else:
        key = (args.method, args.variant)
        if key not in RUNS:
            parser.error(f"unknown follow-up run: {key}")
        run(args.method, args.variant, args.manifest, args.model_path,
            args.output_root, settings_override=RUNS[key])


if __name__ == "__main__":
    main()

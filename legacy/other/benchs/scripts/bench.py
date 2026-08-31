"""Unified benchmark driver for one method on one benchmark.

Usage:
    scripts/bench.py <method> <geneval|oneig|dpg> --model flux2_klein_base
                     [--stage generate|validate|run]
                     [--prompt-set smoke_test|validation|evaluation|full_test]
                     [--skip-eval] [--limit N] [--run-tag TAG]
                     [--grid 1x1|2x2] [--pic-num N] [--resolution N]
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = PROJECT_ROOT / "scripts"
PROMPT_ROOT = PROJECT_ROOT / "prompts"
# External benchmark repos live inside PROJECT_ROOT by default:
# geneval-bench/, OneIG-Benchmark/, ELLA/. Override with env vars if needed.
GENEVAL_ROOT = Path(os.environ.get("GENEVAL_ROOT", str(PROJECT_ROOT / "geneval-bench")))


def prompt_set_candidates(prompt_set: str, *parts: str) -> list[Path]:
    names = [prompt_set]
    if prompt_set == "validation":
        names.append("evaluation")
    elif prompt_set == "evaluation":
        names.append("validation")
    return [PROMPT_ROOT.joinpath(name, *parts) for name in names]


def env_path(name, default):
    return Path(os.environ.get(name, default))


def first_existing(*paths):
    for path in paths:
        path = Path(path)
        if path.exists():
            return path
    return Path(paths[0])


def run(cmd, **kw):
    print(f"$ {' '.join(str(c) for c in cmd)}", flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def config_path(method, model="sd35"):
    # Canonical config: configs/<model>/<method>.yaml.
    cfg = PROJECT_ROOT / "configs" / model / f"{method}.yaml"
    if cfg.exists():
        return cfg
    sys.exit(f"Config not found: {cfg}")


def geneval_paths(args, out_root):
    prompts = env_path(
        "GENEVAL_PROMPTS",
        first_existing(
            *prompt_set_candidates(args.prompt_set, "geneval.jsonl"),
            PROMPT_ROOT / "geneval_25_per_tag_seed42.jsonl",
            GENEVAL_ROOT / "prompts" / "evaluation_metadata.jsonl",
        ),
    )
    out = out_root / "geneval" / f"{args.method}_{args.run_tag}"
    return prompts, out


def generate_geneval(args, cfg, out):
    out.mkdir(parents=True, exist_ok=True)
    gen_cmd = [sys.executable, PROJECT_ROOT / "generation" / "diffusers_generate.py",
               args.prompts, "--config", cfg, "--outdir", out]
    if args.n_samples:
        gen_cmd += ["--n_samples", args.n_samples]
    if args.limit:
        gen_cmd += ["--limit", args.limit]
    run(gen_cmd)


def validate_geneval(args, out):
    if not out.is_dir():
        sys.exit(f"GenEval image dir not found: {out}")
    models = env_path("GENEVAL_MODELS", GENEVAL_ROOT / "models")
    mm_config = os.environ.get(
        "GENEVAL_MM_CONFIG",
        str(GENEVAL_ROOT / "mmdetection/configs/mask2former/"
                          "mask2former_swin-s-p4-w7-224_8xb2-lsj-50e_coco.py"),
    )
    run([sys.executable, SCRIPTS / "eval" / "eval_geneval.py",
         "--image-dir", out, "--models-dir", models, "--mm-config", mm_config])


def run_geneval(args, cfg, out_root):
    prompts, out = geneval_paths(args, out_root)
    args.prompts = prompts
    if args.stage in {"generate", "run"}:
        generate_geneval(args, cfg, out)
    if args.stage == "validate" or (args.stage == "run" and not args.skip_eval):
        validate_geneval(args, out)


def oneig_paths(args, out_root):
    csv = env_path(
        "ONEIG_CSV",
        first_existing(
            *prompt_set_candidates(args.prompt_set, "oneig.csv"),
            PROMPT_ROOT / "oneig_25_per_category_seed42.csv",
            PROJECT_ROOT / "OneIG-Benchmark" / "OneIG-Bench.csv",
        ),
    )
    out = out_root / "oneig" / args.run_tag
    return csv, out


def generate_oneig(args, cfg, out):
    out.mkdir(parents=True, exist_ok=True)
    gen_cmd = [sys.executable, SCRIPTS / "prompts" / "generate_oneig.py", cfg,
               "--csv", args.csv, "--out-dir", out, "--model-name", args.method,
               "--grid", args.grid]
    if args.limit:
        gen_cmd += ["--limit", args.limit]
    run(gen_cmd)


def validate_oneig(args, out):
    if not out.is_dir():
        sys.exit(f"OneIG image dir not found: {out}")
    oneig_root = env_path("ONEIG_ROOT", PROJECT_ROOT / "OneIG-Benchmark")
    eval_cmd = [sys.executable, SCRIPTS / "eval" / "eval_oneig.py",
                "--oneig-root", oneig_root, "--image-dir", out,
                "--model-name", args.method, "--grid", args.grid,
                "--out-dir", out / "eval" / args.method]
    run(eval_cmd)


def run_oneig(args, cfg, out_root):
    csv, out = oneig_paths(args, out_root)
    args.csv = csv
    if args.stage in {"generate", "run"}:
        generate_oneig(args, cfg, out)
    if args.stage == "validate" or (args.stage == "run" and not args.skip_eval):
        validate_oneig(args, out)


def dpg_paths(args, out_root):
    prepared_dpg = PROMPT_ROOT / "dpg_25_per_category_seed42"
    prompts_dir = env_path(
        "DPG_PROMPTS",
        first_existing(
            *prompt_set_candidates(args.prompt_set, "dpg", "prompts"),
            prepared_dpg / "prompts",
            PROJECT_ROOT / "ELLA" / "dpg_bench" / "prompts",
        ),
    )
    csv = env_path(
        "DPG_CSV",
        first_existing(
            *prompt_set_candidates(args.prompt_set, "dpg", "dpg_bench.csv"),
            prepared_dpg / "dpg_bench.csv",
            PROJECT_ROOT / "ELLA" / "dpg_bench" / "dpg_bench.csv",
        ),
    )
    out = out_root / "dpg" / f"{args.method}_{args.run_tag}"
    images = out / "images"
    return prompts_dir, csv, out, images


def generate_dpg(args, cfg, images):
    images.mkdir(parents=True, exist_ok=True)
    gen_cmd = [sys.executable, SCRIPTS / "prompts" / "generate_dpg.py", cfg,
               "--prompts-dir", args.prompts_dir, "--out-dir", images,
               "--pic-num", args.pic_num, "--resolution", args.resolution]
    if args.limit:
        gen_cmd += ["--limit", args.limit]
    run(gen_cmd)


def validate_dpg(args, out, images):
    if not images.is_dir():
        sys.exit(f"DPG image dir not found: {images}")
    dpg_root = env_path("DPG_ROOT", PROJECT_ROOT / "ELLA")
    eval_cmd = [sys.executable, SCRIPTS / "eval" / "eval_dpg.py",
                "--dpg-root", dpg_root, "--image-dir", images,
                "--pic-num", args.pic_num,
                "--resolution", args.resolution, "--out-dir", out / "eval"]
    if args.csv.is_file():
        eval_cmd += ["--csv", args.csv]
    run(eval_cmd)


def run_dpg(args, cfg, out_root):
    prompts_dir, csv, out, images = dpg_paths(args, out_root)
    args.prompts_dir = prompts_dir
    args.csv = csv
    if args.stage in {"generate", "run"}:
        generate_dpg(args, cfg, images)
    if args.stage == "validate" or (args.stage == "run" and not args.skip_eval):
        validate_dpg(args, out, images)


def parse_args():
    from datetime import datetime
    p = argparse.ArgumentParser()
    p.add_argument("method")
    p.add_argument("bench", choices=["geneval", "oneig", "dpg"])
    p.add_argument("--model", default="sd35", choices=["sd35", "flux2_klein_base", "cosmos2"])
    p.add_argument("--stage", default="run", choices=["generate", "validate", "run"])
    p.add_argument("--prompt-set", default="validation",
                   choices=["smoke_test", "validation", "evaluation", "full_test"])
    p.add_argument("--run-tag", default=datetime.now().strftime("%d%m%Y"))
    p.add_argument("--out-root", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--n_samples", type=int, default=4, help="geneval images per prompt")
    p.add_argument("--skip-eval", action="store_true")
    p.add_argument("--grid", default="2x2", choices=["1x1", "2x2"], help="oneig only")
    p.add_argument("--pic-num", type=int, default=4, help="dpg only")
    p.add_argument("--resolution", type=int, default=1024, help="dpg only")
    return p.parse_args()


def main():
    args = parse_args()
    if args.prompt_set == "evaluation":
        args.prompt_set = "validation"
    cfg = config_path(args.method, args.model) if args.stage in {"generate", "run"} else None
    base_out = Path(args.out_root) if args.out_root else PROJECT_ROOT / "outputs"
    out_root = base_out / args.model
    out_root.mkdir(parents=True, exist_ok=True)

    dispatch = {"geneval": run_geneval, "oneig": run_oneig, "dpg": run_dpg}
    dispatch[args.bench](args, cfg, out_root)


if __name__ == "__main__":
    main()

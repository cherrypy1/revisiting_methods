from __future__ import annotations

import argparse
from pathlib import Path


def cmd_status(args) -> None:
    target = Path(args.campaign).expanduser()
    from .runs import status

    value = status(target)
    print(f"run={value['root']} fingerprint={value['fingerprint']}")
    print(
        f"  total={value['total']} generated={value['generated']} "
        f"evaluated={value['evaluated']} failed={value['failed']}"
    )
    for job in value["active_jobs"]:
        print(
            f"  job={job['job_id']} state={job['state']} "
            f"phase={job['phase']} category={job.get('category') or 'all'}"
        )


def cmd_worker(args) -> None:
    from .core.worker import run_shard
    run_shard(args.shard)


def cmd_prompts(args) -> None:
    from collections import Counter
    from .benchmarks.registry import get_benchmark
    ps = get_benchmark(args.bench).prompts()
    cnt = Counter(p.category for p in ps)
    print(f"{args.bench}: {len(ps)} prompts")
    for k, v in sorted(cnt.items()):
        print(f"  {k}: {v}")
    for p in ps[:args.n]:
        print(f"  [{p.category}] {p.id}: {p.text[:70]}")


def cmd_run(args) -> None:
    from .runs import RunRequest, create, load, submit_stage

    if args.run_dir:
        paths, data, refs = load(args.run_dir)
    else:
        missing = [
            name
            for name in ("model", "method", "attend", "benchmark")
            if getattr(args, name) is None
        ]
        if missing:
            raise SystemExit("missing selectors: " + ", ".join("--" + name for name in missing))
        request = RunRequest(
            model=args.model,
            method=args.method,
            attend=args.attend,
            benchmark=args.benchmark,
            seed=args.seed,
            samples=args.samples,
            category=args.category,
            prompt_id=args.prompt_id,
            prompt_ids=(
                tuple(value.strip() for value in args.prompt_ids.split(","))
                if args.prompt_ids
                else None
            ),
            limit=args.limit,
            sample_seed=args.sample_seed,
            subjects_path=args.subjects,
            prompt_file=args.prompt_file,
        )
        paths, data, refs = create(request, args.output_root)
    if args.category:
        if data["request"]["benchmark"] != "oneig":
            raise SystemExit("--category is available only for OneIG")
        refs = [ref for ref in refs if ref.category == args.category]
    submitted = submit_stage(
        paths,
        data,
        refs,
        args.stage,
        shard_size=args.shard_size,
        partition=args.partition,
        gpu_type=args.gpu_type,
        cpus=args.cpus,
        account=args.account,
        allow_partial=args.allow_partial,
        walltime=args.walltime,
    )
    print(f"run: {paths.root}")
    if not submitted:
        print(f"nothing to submit for stage={args.stage}")
    for job in submitted:
        print(
            f"submitted {job['job_id']} phase={job['phase']} "
            f"category={job.get('category') or 'all'}"
        )


def cmd_cancel(args) -> None:
    from .runs import cancel

    job_ids = cancel(args.run_dir)
    print("cancelled: " + (" ".join(job_ids) if job_ids else "no active jobs"))


def main(argv=None) -> None:
    from .runs import ATTEND_MODES, BENCHMARKS, METHODS, MODELS

    ap = argparse.ArgumentParser(prog="cfgbench")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("status", help="show run progress")
    s.add_argument("campaign", help="fingerprinted run directory")
    s.set_defaults(func=cmd_status)

    w = sub.add_parser("worker", help="run one shard (internal; also manual)")
    w.add_argument("--shard", required=True, help="shard json file")
    w.set_defaults(func=cmd_worker)

    pr = sub.add_parser("prompts", help="inspect a benchmark's prompts")
    pr.add_argument("bench", help="geneval | oneig | dpg | tiif")
    pr.add_argument("-n", type=int, default=0, help="show first N prompts")
    pr.set_defaults(func=cmd_prompts)

    r = sub.add_parser("run", help="create or resume a fingerprinted run")
    r.add_argument("--run", dest="run_dir", help="existing fingerprinted run directory")
    r.add_argument("--model", choices=MODELS)
    r.add_argument("--method", choices=METHODS)
    r.add_argument("--attend", choices=ATTEND_MODES)
    r.add_argument("--benchmark", choices=BENCHMARKS)
    r.add_argument("--stage", choices=["generate", "validate"], default="generate")
    r.add_argument("--category", choices=["object", "text", "reasoning"])
    r.add_argument("--prompt-id")
    r.add_argument("--prompt-ids", help="comma-separated id or category/id values")
    r.add_argument("--limit", type=int, help="randomly select at most N prompts")
    r.add_argument("--sample-seed", type=int, default=0)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--samples", type=int, default=1)
    r.add_argument("--subjects", help="YAML with category/prompt_id subject overrides")
    r.add_argument("--prompt-file", help="JSON manifest for --benchmark custom")
    r.add_argument("--shard-size", type=int)
    r.add_argument(
        "--allow-partial",
        action="store_true",
        help="validate only images that have already been generated",
    )
    r.add_argument("--output-root")
    r.add_argument("--partition", default="rocky")
    r.add_argument("--gpu-type", default="v100")
    r.add_argument("--cpus", type=int, default=6)
    r.add_argument("--account", default="")
    r.add_argument("--walltime", help="Slurm time limit, for example 2:00:00")
    r.set_defaults(func=cmd_run)

    c = sub.add_parser("cancel", help="cancel all active jobs of a run")
    c.add_argument("run_dir")
    c.set_defaults(func=cmd_cancel)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

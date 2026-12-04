from __future__ import annotations

import re
import shlex
import subprocess
from pathlib import Path


def _run(args, timeout=60):
    return subprocess.run(
        [str(value) for value in args],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def python_for(phase, benchmark):
    if phase == "eval" and benchmark == "geneval":
        return Path.home() / ".venv_geneval_eval" / "bin" / "python"
    return Path.home() / "_.venv" / ".venv" / "bin" / "python"


def walltime_for(phase, benchmark, category=None):
    if phase == "gen":
        return "12:00:00"
    if benchmark == "geneval":
        return "5:00:00"
    if benchmark == "oneig" and category == "object":
        return "6:00:00"
    return "1:20:00"


def worker_command(repo_root, shard, phase, benchmark):
    python = python_for(phase, benchmark)
    tmp = "/tmp/assergievskii/cfgbench-${SLURM_JOB_ID}"
    parts = [
        "module swap gnu8 gnu14/14.1 2>/dev/null || module load gnu14/14.1",
        f"export VIRTUAL_ENV={shlex.quote(str(python.parent.parent))}",
        f"export PATH={shlex.quote(str(python.parent))}:$PATH",
        f"export TMPDIR=${{SLURM_TMPDIR:-{tmp}}}",
        'mkdir -p "$TMPDIR"',
        f"cd {shlex.quote(str(repo_root))}",
        f"{shlex.quote(str(python))} -m cfgbench worker --shard {shlex.quote(str(shard))}",
    ]
    return "; ".join(parts)


def submit(
    repo_root,
    shard,
    logs,
    phase,
    benchmark,
    category=None,
    partition="rocky",
    gpu_type="v100",
    cpus=6,
    account="",
    walltime=None,
    dependency=None,
):
    logs = Path(logs)
    logs.mkdir(parents=True, exist_ok=True)
    name = Path(shard).stem[:80]
    args = [
        "sbatch",
        "-p",
        partition,
        "--gres",
        f"gpu:{gpu_type}:1" if gpu_type else "gpu:1",
        "-c",
        str(cpus),
        "-t",
        walltime or walltime_for(phase, benchmark, category),
        "-J",
        name,
        "-o",
        str(logs / f"%j__{name}.out"),
    ]
    if account:
        args += ["-A", account]
    if dependency:
        args += ["--dependency", "afterok:" + ":".join(dependency)]
    args += ["--wrap", worker_command(repo_root, shard, phase, benchmark)]
    result = _run(args)
    if result.returncode:
        raise RuntimeError(f"sbatch failed: {result.stderr.strip() or result.stdout.strip()}")
    match = re.search(r"Submitted batch job (\d+)", result.stdout)
    if not match:
        raise RuntimeError(f"cannot parse sbatch output: {result.stdout!r}")
    return match.group(1)


def states(job_ids):
    ids = {str(job_id) for job_id in job_ids if job_id}
    if not ids:
        return {}
    try:
        result = _run(["squeue", "-h", "-u", "assergievskii", "-o", "%i|%T"])
    except (FileNotFoundError, subprocess.TimeoutExpired) as error:
        raise RuntimeError("cannot inspect active Slurm jobs") from error
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    out = {}
    for line in result.stdout.splitlines():
        job_id, _, state = line.partition("|")
        job_id = job_id.strip()
        if job_id in ids:
            out[job_id] = state.strip()
    return out


def active(job_ids):
    return states(job_ids)


def cancel(job_ids):
    ids = sorted({str(job_id) for job_id in job_ids if job_id})
    if not ids:
        return
    try:
        result = _run(["scancel", *ids])
    except FileNotFoundError as error:
        raise RuntimeError("scancel is not available") from error
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())

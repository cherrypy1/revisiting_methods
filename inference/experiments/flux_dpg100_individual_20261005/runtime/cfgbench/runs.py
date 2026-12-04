from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from .benchmarks.base import PromptSpec
from .benchmarks.registry import get_benchmark
from .config import REPO_ROOT, load_method_params, method_config_path
from .core import manifest as M
from .core.direct_slurm import active, cancel as cancel_jobs, submit
from .core.layout import CampaignPaths, ItemRef, eval_done, gen_done, read_json, write_json_atomic
from .core.shard import Shard


HYBRID_METHODS = [
    "apg_adaptive_pcgrad",
    "apg_adaptive_need",
    "apg_adaptive_curriculum",
    "apg_joint_c025",
    "apg_joint_c050",
    "apg_joint_c100",
]
METHODS = [
    "no_cfg",
    "cfg",
    "cfgpp",
    "cfg0s",
    "apg",
    "tcfg",
    "pag",
    "sag",
    "seg",
    "oseg",
    *HYBRID_METHODS,
]
ATTEND_MODES = ["off", "latent", "positive", "negative"]
BENCHMARKS = ["geneval", "oneig", "dpg", "tiif", "custom"]
SEG_CONFIG = "seg_sigma10"
MODEL_ID = "black-forest-labs/FLUX.2-klein-base-4B"
SANA_METHODS = METHODS[:10]
MODELS = ["flux2_klein_base", "sana"]


@dataclass
class RunRequest:
    model: str
    method: str
    attend: str
    benchmark: str
    seed: int = 0
    samples: int = 1
    category: str | None = None
    prompt_id: str | None = None
    prompt_ids: tuple[str, ...] | None = None
    limit: int | None = None
    sample_seed: int = 0
    subjects_path: str | None = None
    prompt_file: str | None = None


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _source_hash(model="flux2_klein_base"):
    root = REPO_ROOT / "pipelines" / model
    if model == "flux2_klein_base":
        files = [
            root / "cfg.py",
            root / "pipeline.py",
            root / "attend.py",
            root / "conform.py",
        ]
        files += sorted((root / "guidance").glob("*.py"))
    else:
        files = sorted(root.glob("*.py"))
    digest = hashlib.sha256()
    for path in files:
        digest.update(str(path.relative_to(REPO_ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _method_config(model, method):
    name = SEG_CONFIG if model == "flux2_klein_base" and method == "seg" else method
    path = method_config_path(model, name)
    if path is None:
        raise FileNotFoundError(f"no config for {model}/{method}")
    params = load_method_params(path)
    params.setdefault("method", method)
    return path, params


def _custom_prompts(path):
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"prompt manifest not found: {path}")
    payload = json.loads(path.read_text())
    if isinstance(payload, dict):
        payload = payload.get("prompts")
    if not isinstance(payload, list) or not payload:
        raise ValueError("custom prompt manifest must contain a non-empty list")

    prompts = []
    used = set()
    for row in payload:
        if not isinstance(row, dict):
            raise ValueError("each custom prompt must be an object")
        prompt_id = row.get("id")
        text = row.get("text")
        category = row.get("category", "custom")
        groups = row.get("token_groups", [])
        if not isinstance(prompt_id, str) or not prompt_id:
            raise ValueError("custom prompt id must be a non-empty string")
        if prompt_id in used:
            raise ValueError(f"duplicate custom prompt id: {prompt_id}")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"custom prompt {prompt_id!r} has no text")
        if not isinstance(category, str) or not category:
            raise ValueError(f"custom prompt {prompt_id!r} has no category")
        if not isinstance(groups, list) or not groups:
            raise ValueError(f"token_groups for {prompt_id!r} must be a list")
        cursor = 0
        for group in groups:
            if not isinstance(group, list) or not group:
                raise ValueError(f"empty token group in prompt {prompt_id!r}")
            if not all(isinstance(member, str) and member for member in group):
                raise ValueError(f"invalid token group in prompt {prompt_id!r}")
            for member in group:
                start = text.find(member, cursor)
                if start < 0:
                    raise ValueError(
                        f"token phrase {member!r} is absent from prompt {prompt_id!r}"
                    )
                cursor = start + len(member)
        used.add(prompt_id)
        if row.get("meta") is not None and not isinstance(row["meta"], dict):
            raise ValueError(f"meta for prompt {prompt_id!r} must be an object")
        meta = dict(row.get("meta") or {})
        meta["token_groups"] = groups
        prompts.append(PromptSpec(prompt_id, text, category, meta))
    return prompts


def _prompts(request):
    if request.benchmark == "custom":
        if not request.prompt_file:
            raise ValueError("custom benchmark requires --prompt-file")
        prompts = _custom_prompts(request.prompt_file)
    else:
        if request.prompt_file:
            raise ValueError("--prompt-file is available only for --benchmark custom")
        prompts = get_benchmark(request.benchmark).prompts()
    if request.category:
        prompts = [prompt for prompt in prompts if prompt.category == request.category]
    if request.prompt_id:
        prompts = [prompt for prompt in prompts if prompt.id == request.prompt_id]
    if request.prompt_ids:
        selected = []
        used = set()
        for value in request.prompt_ids:
            value = value.strip()
            if not value:
                raise ValueError("prompt_ids must not contain empty values")
            category, slash, prompt_id = value.partition("/")
            if not slash:
                prompt_id = category
                matches = [prompt for prompt in prompts if prompt.id == prompt_id]
            else:
                matches = [
                    prompt
                    for prompt in prompts
                    if prompt.category == category and prompt.id == prompt_id
                ]
            if not matches:
                raise ValueError(f"prompt id {value!r} was not found")
            if len(matches) > 1:
                raise ValueError(
                    f"prompt id {value!r} is ambiguous; use category/prompt_id"
                )
            key = (matches[0].category, matches[0].id)
            if key in used:
                raise ValueError(f"prompt id {value!r} is duplicated")
            used.add(key)
            selected.append(matches[0])
        prompts = selected
    if not prompts:
        raise ValueError("the prompt selection is empty")
    if request.limit is not None and len(prompts) > request.limit:
        prompts = random.Random(request.sample_seed).sample(prompts, request.limit)
    return prompts


def _subjects(path):
    if not path:
        return {}
    import yaml

    data = yaml.safe_load(Path(path).expanduser().read_text()) or {}
    if not isinstance(data, dict):
        raise ValueError("subjects YAML must be a category/prompt_id mapping")
    for key, phrases in data.items():
        if not isinstance(key, str) or "/" not in key:
            raise ValueError("subjects YAML keys must use category/prompt_id")
        if not isinstance(phrases, list) or not all(
            isinstance(phrase, str) and phrase for phrase in phrases
        ):
            raise ValueError(f"subjects for {key!r} must be a list of phrases")
    return data


def resolve(request):
    if request.model not in MODELS:
        raise ValueError(f"unknown model {request.model!r}")
    if request.method not in METHODS:
        raise ValueError(f"unknown method {request.method!r}")
    if request.model == "sana" and request.method not in SANA_METHODS:
        raise ValueError(f"method {request.method!r} is not available for sana")
    if request.attend not in ATTEND_MODES:
        raise ValueError(f"unknown attend mode {request.attend!r}")
    if request.model == "sana" and request.attend != "off":
        raise ValueError("sana supports only attend=off")
    if request.method == "no_cfg" and request.attend not in {"off", "latent"}:
        raise ValueError("no_cfg supports only attend=off and attend=latent")
    if request.method in HYBRID_METHODS and request.attend != "latent":
        raise ValueError("APG+A&E+CONFORM aliases require attend=latent")
    if request.method in HYBRID_METHODS and request.subjects_path:
        raise ValueError("APG+A&E+CONFORM aliases use spaCy semantic groups")
    if request.benchmark not in BENCHMARKS:
        raise ValueError(f"unknown benchmark {request.benchmark!r}")
    if request.category and request.benchmark != "oneig":
        raise ValueError("--category is available only for OneIG")
    if request.category and request.category not in {"object", "text", "reasoning"}:
        raise ValueError("OneIG category must be object, text, or reasoning")
    if request.samples < 1:
        raise ValueError("samples must be positive")
    if request.limit is not None and request.limit < 1:
        raise ValueError("limit must be positive")
    if request.prompt_ids is not None and not request.prompt_ids:
        raise ValueError("prompt_ids must not be empty")
    judge_path = None
    if request.benchmark == "tiif":
        judge = os.environ.get("TIIF_JUDGE")
        if not judge:
            raise ValueError("TIIF_JUDGE must point to local Qwen2.5-VL-7B-Instruct weights")
        judge_path = str(Path(judge).expanduser().resolve())
    path, params = _method_config(request.model, request.method)
    if request.model == "flux2_klein_base":
        params["attend"] = request.attend
        model_id = MODEL_ID
    else:
        model_path = os.environ.get("SANA_PATH")
        if not model_path:
            raise ValueError("SANA_PATH must point to the local SANA diffusers checkpoint")
        model_id = str(Path(model_path).expanduser().resolve())
    prompts = _prompts(request)
    subjects = _subjects(request.subjects_path)
    request_data = asdict(request)
    request_data.pop("subjects_path", None)
    request_data.pop("prompt_file", None)
    resolved = {
        "request": request_data,
        "model_id": model_id,
        "method_config": {
            "path": str(path.relative_to(REPO_ROOT)),
            "generation_params": params,
        },
        "prompts": [
            {
                "id": prompt.id,
                "category": prompt.category,
                "text": prompt.text,
                "meta": prompt.meta,
            }
            for prompt in prompts
        ],
        "subjects": subjects,
        "prompt_manifest_hash": (
            hashlib.sha256(Path(request.prompt_file).expanduser().read_bytes()).hexdigest()
            if request.benchmark == "custom" else None
        ),
        "source": _source_hash(request.model),
    }
    if judge_path:
        resolved["tiif_judge"] = judge_path
    fingerprint = hashlib.sha256(_json(resolved).encode()).hexdigest()[:16]
    return resolved, fingerprint, prompts


def create(request, output_root=None):
    resolved, fingerprint, prompts = resolve(request)
    base = Path(output_root).expanduser() if output_root else REPO_ROOT / "outputs" / "runs"
    root = base / request.model / request.benchmark / request.method / request.attend / fingerprint
    paths = CampaignPaths(root)
    pipeline = (
        "pipelines.flux2_klein_base.pipeline"
        if request.model == "flux2_klein_base"
        else f"pipelines.sana.{request.method}"
    )
    model_config = {
        "pipeline": pipeline,
        "pretrained": resolved["model_id"],
        "generation_params": resolved["method_config"]["generation_params"],
    }
    data = {
        "version": 1,
        "fingerprint": fingerprint,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "request": asdict(request),
        "model_config": model_config,
        "subjects": resolved["subjects"],
        "prompts": resolved["prompts"],
        "prompt_manifest_hash": resolved.get("prompt_manifest_hash"),
        "source_hash": resolved["source"],
    }
    if request.benchmark == "tiif":
        data["tiif_judge"] = resolved["tiif_judge"]
    if paths.run_config.is_file():
        old = read_json(paths.run_config)
        if old and old.get("fingerprint") != fingerprint:
            raise RuntimeError(f"run directory belongs to another fingerprint: {root}")
        if old and old.get("created_at"):
            data["created_at"] = old["created_at"]
    write_json_atomic(paths.run_config, data)
    paths.ensure()
    items = []
    for prompt in prompts:
        for sample in range(request.samples):
            ref = ItemRef(
                request.model,
                request.method,
                request.benchmark,
                prompt.category,
                prompt.id,
                sample,
            )
            items.append(M.ManifestItem(ref, prompt.text, prompt.meta))
    M.write_manifest(paths, items)
    return paths, data, [item.ref for item in items]


def load(run_dir):
    paths = CampaignPaths(Path(run_dir).expanduser())
    data = read_json(paths.run_config)
    if not data:
        raise FileNotFoundError(f"run.json not found in {paths.root}")
    refs = M.load_manifest(paths)
    if not refs:
        raise RuntimeError(f"manifest is empty in {paths.root}")
    return paths, data, refs


def _jobs(paths):
    return read_json(paths.root / "jobs.json") or []


def _save_jobs(paths, jobs):
    write_json_atomic(paths.root / "jobs.json", jobs)


def active_jobs(paths, phase=None):
    jobs = _jobs(paths)
    states = active([job.get("job_id") for job in jobs])
    out = []
    for job in jobs:
        state = states.get(str(job.get("job_id")))
        if state and (phase is None or job.get("phase") == phase):
            out.append({**job, "state": state})
    return out


def _covered(paths, phase):
    item_ids = set()
    for job in active_jobs(paths, phase):
        shard_path = job.get("shard")
        if not shard_path or not Path(shard_path).is_file():
            raise RuntimeError(f"active job {job['job_id']} has no readable shard file")
        item_ids.update(Shard.load(shard_path).item_ids)
    return item_ids


def _chunks(values, size):
    return [values[index : index + size] for index in range(0, len(values), size)]


def _generation_shards(paths, data, refs, shard_size):
    fingerprint = data["fingerprint"]
    covered = _covered(paths, "gen")
    pending = [
        ref
        for ref in refs
        if not gen_done(paths, ref, fingerprint) and ref.item_id not in covered
    ]
    shards = []
    for part, chunk in enumerate(_chunks(pending, shard_size)):
        shards.append(
            Shard(
                data["request"]["model"],
                data["request"]["method"],
                data["request"]["benchmark"],
                "gen",
                [ref.item_id for ref in chunk],
                str(paths.root),
                seed=int(data["request"]["seed"]),
                run_config=str(paths.run_config),
                fingerprint=fingerprint,
                part=part,
            )
        )
    return shards


def _validation_shards(paths, data, refs, allow_partial=False):
    fingerprint = data["fingerprint"]
    missing = [ref for ref in refs if not gen_done(paths, ref, fingerprint)]
    if missing and not allow_partial:
        raise RuntimeError(
            f"validation requires a complete generated set: {len(missing)} images are missing"
        )
    if allow_partial:
        refs = [ref for ref in refs if gen_done(paths, ref, fingerprint)]
    covered = _covered(paths, "eval")
    pending = [
        ref
        for ref in refs
        if not eval_done(paths, ref, fingerprint) and ref.item_id not in covered
    ]
    benchmark = data["request"]["benchmark"]
    if benchmark == "oneig":
        groups = {}
        for ref in pending:
            groups.setdefault(ref.category, []).append(ref)
    else:
        groups = {None: pending}
    shards = []
    for part, (category, items) in enumerate(sorted(groups.items(), key=lambda x: str(x[0]))):
        if not items:
            continue
        shards.append(
            Shard(
                data["request"]["model"],
                data["request"]["method"],
                benchmark,
                "eval",
                [ref.item_id for ref in items],
                str(paths.root),
                category=category,
                seed=int(data["request"]["seed"]),
                run_config=str(paths.run_config),
                fingerprint=fingerprint,
                part=part,
            )
        )
    return shards


def submit_stage(
    paths,
    data,
    refs,
    stage,
    shard_size=None,
    partition="rocky",
    gpu_type="v100",
    cpus=6,
    account="",
    allow_partial=False,
    walltime=None,
):
    if stage not in {"generate", "validate"}:
        raise ValueError("stage must be generate or validate")
    if stage == "validate" and data["request"]["benchmark"] == "custom":
        raise ValueError("custom prompt runs support generation only")
    if stage == "generate":
        if allow_partial:
            raise ValueError("allow_partial is available only for validation")
        if shard_size is not None and shard_size < 1:
            raise ValueError("shard size must be positive")
        size = shard_size if shard_size is not None else (
            100 if data["request"]["attend"] == "off" else 25
        )
        shards = _generation_shards(paths, data, refs, size)
    else:
        shards = _validation_shards(paths, data, refs, allow_partial=allow_partial)
    shard_dir = paths.root / "shards"
    jobs = _jobs(paths)
    submitted = []
    for shard in shards:
        suffix = hashlib.sha256(_json(shard.item_ids).encode()).hexdigest()[:8]
        path = shard.save(shard_dir / f"{shard.name}_{suffix}.json")
        job_id = submit(
            repo_root=REPO_ROOT,
            shard=path,
            logs=paths.logs,
            phase=shard.phase,
            benchmark=shard.bench,
            category=shard.category,
            partition=partition,
            gpu_type=gpu_type,
            cpus=cpus,
            account=account,
            walltime=walltime,
        )
        row = {
            "job_id": job_id,
            "phase": shard.phase,
            "category": shard.category,
            "shard": str(path),
            "submitted_at": datetime.now(timezone.utc).isoformat(),
        }
        jobs.append(row)
        submitted.append(row)
        _save_jobs(paths, jobs)
    _save_jobs(paths, jobs)
    return submitted


def status(run_dir):
    paths, data, refs = load(run_dir)
    fingerprint = data["fingerprint"]
    generated = sum(gen_done(paths, ref, fingerprint) for ref in refs)
    evaluated = sum(eval_done(paths, ref, fingerprint) for ref in refs)
    failed = sum(
        (read_json(paths.sidecar(ref)) or {}).get("status") == "failed" for ref in refs
    )
    return {
        "root": str(paths.root),
        "fingerprint": fingerprint,
        "total": len(refs),
        "generated": generated,
        "evaluated": evaluated,
        "failed": failed,
        "active_jobs": active_jobs(paths),
    }


def cancel(run_dir):
    paths, _, _ = load(run_dir)
    jobs = active_jobs(paths)
    cancel_jobs([job["job_id"] for job in jobs])
    return [job["job_id"] for job in jobs]

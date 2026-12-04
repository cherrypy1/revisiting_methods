"""Freeze, run, verify and submit the FLUX representation pilot without editing native pipelines."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import random
import statistics
import subprocess
import time
import uuid
from pathlib import Path

from flux_dpg100_individual import CONFIGS, REPO_ROOT, class_for, pipeline_for, settings_for
from flux_repr_observer import FluxObserver, LAYERS, SNAPSHOTS

METHODS = tuple(CONFIGS)
STUDY = "flux_repr_pilot_20261030"
WORDS = {
    "drawtext27": ["trees", "growth is a continuous process"],
    "whoops16": ["Greta Thunberg", "plastic cup"],
    "localized21": ["wooden planks", "shadows"],
    "170": ["high heels", "mop"],
    "COCOval2014000000424349": ["pizza", "oven"],
    "partiprompts16": ["teddy bear", "motorcycle helmet"],
    "partiprompts134": ["frog", "newspaper"],
    "localized19": ["text", "buttons"],
    "partiprompts297": ["square-shaped apples", "green leaves"],
    "partiprompts19": ["pandas", "tennis"],
    "diffusiondb16": ["Titan Katowice 2014", "iBuyPower Katowice 2014"],
    "diffusiondb22": ["grey wings", "monocle"],
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(temporary, path)


def save_tensor(path, value):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def load_tensor(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=True)


def checked_score(value):
    if type(value) not in (float, int) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"invalid DPG score: {value!r}")
    return float(value)


def source_files():
    files = [REPO_ROOT / "pipelines/flux2_klein_base" / f"{m}.py" for m in METHODS]
    files += [REPO_ROOT / "configs/flux2_klein_base" / f"{CONFIGS[m]}.yaml" for m in METHODS]
    files += [REPO_ROOT / "pipelines/flux2_klein_base/attend.py",
              REPO_ROOT / "cfgbench/models/diffusers_adapter.py",
              REPO_ROOT / "cfgbench/benchmarks/dpg.py",
              REPO_ROOT / "cfgbench/benchmarks/dpg_runner.py"]
    files += [REPO_ROOT / "tools" / name for name in (
        "flux_repr_observer.py", "flux_repr_pilot.py",
        "flux_repr_pilot.sbatch", "flux_dpg100_individual.py", "sana_dpg100.py")]
    return {str(p.relative_to(REPO_ROOT)): digest(p) for p in files}


def select_prompts(source_manifest, source_root, settings):
    original = json.loads(Path(source_manifest).read_text())
    prompts = original["prompts"]
    if len(prompts) != 100 or len({p["id"] for p in prompts}) != 100:
        raise ValueError("expected the original common 100 DPG prompts")
    values, provenance = {}, {}
    for method in METHODS:
        run = Path(source_root) / method / "current"
        config = json.loads((run / "run.json").read_text())
        if (config["settings"] != settings[method] or config["pipeline"] != pipeline_for(method)
                or config["prompt_manifest_sha256"] != digest(source_manifest)):
            raise ValueError(f"source scores do not use the selected settings: {run}")
        provenance[method] = {"run_sha256": digest(run / "run.json"), "scores_sha256": {}}
        for p in prompts:
            path = run / "scores" / f"{p['id']}.json"
            score = json.loads(path.read_text())
            if score["id"] != p["id"]:
                raise ValueError(f"wrong score ID in {path}")
            values.setdefault(p["id"], {})[method] = checked_score(score["dpg"])
            provenance[method]["scores_sha256"][p["id"]] = digest(path)
    random_ids = random.Random(0).sample(sorted(values), 8)
    by_id = {p["id"]: p for p in prompts}
    extra = sorted((pid for pid in values if pid not in random_ids),
                   key=lambda pid: (-statistics.pstdev(values[pid].values()), pid))[:4]
    selected = []
    for pid in random_ids + extra:
        p = by_id[pid]
        words = WORDS.get(pid)
        if words is None or len(words) != 2 or any(word not in p["text"] for word in words):
            raise ValueError(f"two exact manually checked phrases are required for {pid}")
        selected.append({**p, "group": "random" if pid in random_ids else "disagreement",
                         "words": words, "source_scores": values[pid],
                         "source_spread": statistics.pstdev(values[pid].values())})
    return {"study": STUDY, "selection_seed": 0, "seeds": [0, 1], "prompts": selected,
            "selection": "8 random IDs, then 4 highest population SD across 9 current FLUX methods; ties by ID",
            "source_manifest_sha256": digest(source_manifest), "source_provenance": provenance}


def freeze(root, source_manifest, source_root, model_path):
    settings = {m: settings_for(m, "current") for m in METHODS}
    manifest = select_prompts(source_manifest, source_root, settings)
    root = Path(root)
    manifest_path = root / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("existing pilot manifest differs")
    write_json(manifest_path, manifest)
    versions = {p: importlib.metadata.version(p) for p in ("torch", "diffusers", "transformers", "numpy", "Pillow")}
    plan = {"study": STUDY, "manifest_sha256": digest(manifest_path),
            "methods": {m: {"pipeline": pipeline_for(m), "class": class_for(m), "settings": settings[m]}
                        for m in METHODS}, "source_root": str(Path(source_root).resolve()),
            "model_path": str(Path(model_path).resolve()), "dtype": "float16",
            "snapshots": list(SNAPSHOTS), "layers": list(LAYERS), "versions": versions,
            "code_sha256": source_files(),
            "analysis_baseline_sha256": digest(REPO_ROOT / "tools/flux_repr_report.py"),
            "feature_pool": [8, 8], "attention_query_grid_max": 32,
            "attention_normalization": "all native keys including image and template/padding positions",
            "replay": "native pipeline, scheduler output forced to the full 31-state CFG path; no VAE decode"}
    path = root / "plan.json"
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError("existing pilot plan differs")
    write_json(path, plan)
    print(json.dumps({"frozen": str(root), "prompts": [p["id"] for p in manifest["prompts"]],
                      "generations": 216}, ensure_ascii=False), flush=True)


def read_study(root):
    root = Path(root)
    plan = json.loads((root / "plan.json").read_text())
    manifest = json.loads((root / "manifest.json").read_text())
    if plan["manifest_sha256"] != digest(root / "manifest.json") or plan["code_sha256"] != source_files():
        raise ValueError("pilot source code or manifest differs from the frozen study")
    if len(manifest["prompts"]) != 12 or manifest["seeds"] != [0, 1]:
        raise ValueError("invalid study dimensions")
    for package, version in plan["versions"].items():
        if importlib.metadata.version(package) != version:
            raise ValueError(f"runtime version changed: {package}")
    return manifest, plan


def sample_dir(root, method, seed, pid):
    return Path(root) / "runs" / method / f"seed{seed}" / pid


def sample_identity(root, method, seed, prompt):
    return {"plan_sha256": digest(Path(root) / "plan.json"), "method": method,
            "seed": seed, "prompt_id": prompt["id"], "text_sha256":
            hashlib.sha256(prompt["text"].encode()).hexdigest()}


def valid_record(directory, identity=None, deep=False):
    try:
        record = json.loads((directory / "record.json").read_text())
        if identity is not None and record["identity"] != identity:
            return False
        if set(record["files"]) != {"image.png", "trajectory.pt", "replay.pt"}:
            return False
        for name, entry in record["files"].items():
            path = directory / name
            if path.stat().st_size != entry["size"] or (deep and digest(path) != entry["sha256"]):
                return False
        return record["steps"] == 30 and record["snapshots"] == list(SNAPSHOTS)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def token_metadata(pipe, prompt):
    from pipelines.flux2_klein_base.attend import Subject, prompt_tokens
    subjects = [Subject(word, prompt["text"].index(word), prompt["text"].index(word) + len(word))
                for word in prompt["words"]]
    tokens = prompt_tokens(pipe.tokenizer, prompt["text"], subjects, max_length=512)
    return {"words": prompt["words"], "groups": tokens.metadata(),
            "word_indices": [[tokens.token_positions[i] for i in group] for group in tokens.groups],
            "prompt_indices": tokens.token_positions,
            "token_ids": tokens.token_ids, "token_text": tokens.token_text}


def load_handle(plan, method):
    from cfgbench.models.registry import get_model
    entry = plan["methods"][method]
    handle = get_model("flux2_klein_base").load({
        "pipeline": entry["pipeline"], "pretrained": plan["model_path"],
        "generation_params": entry["settings"]})
    if type(handle.pipe).__name__ != entry["class"]:
        raise ValueError("wrong native pipeline class")
    return handle


def capture(handle, prompt, seed, reference=None):
    tokens = token_metadata(handle.pipe, prompt)
    with FluxObserver(handle.pipe, tokens, reference=reference) as observer:
        result = handle.generate(prompt["text"], seed=seed,
                                 output_type="pil" if reference is None else "latent")[0]
    payload = observer.payload()
    del observer
    return result, payload


def save_image(image, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    image.convert("RGB").save(temporary, format="PNG")
    os.replace(temporary, path)


def smoke(root):
    import torch
    manifest, plan = read_study(root)
    prompt, reference = manifest["prompts"][0], None
    result = {}
    for method in METHODS:
        handle = load_handle(plan, method)
        try:
            plain = handle.generate(prompt["text"], seed=0)[0].convert("RGB")
            observed, trace = capture(handle, prompt, 0)
            observed = observed.convert("RGB")
            if plain.size != (1024, 1024) or observed.tobytes() != plain.tobytes():
                raise RuntimeError(f"instrumentation changed the native {method} PNG")
            if method == "cfg":
                reference = trace
            _, replay = capture(handle, prompt, 0, reference=reference)
            if not all(torch.equal(a, b) for a, b in zip(replay["latents"], reference["latents"])):
                raise RuntimeError("forced replay did not preserve the CFG path")
            output = Path(root) / "smoke" / method
            save_image(plain, output / "plain.png")
            save_image(observed, output / "observed.png")
            result[method] = {"native_pixels_equal": True, "full_coverage": True,
                              "branches": sorted({k.split('|')[1] for k in trace['features']}),
                              "initial_latent_sha256": trace["initial_latent_sha256"]}
            print("SMOKE PASS", method, result[method], flush=True)
        finally:
            handle.close()
    if len({v["initial_latent_sha256"] for v in result.values()}) != 1:
        raise RuntimeError("native pipelines have different initial noise")
    write_json(Path(root) / "smoke.json", {"plan_sha256": digest(Path(root) / "plan.json"),
                                           "passed": True, "methods": result})


def run_method(root, method):
    from PIL import Image
    import torch
    manifest, plan = read_study(root)
    smoke_result = json.loads((Path(root) / "smoke.json").read_text())
    if not smoke_result["passed"] or smoke_result["plan_sha256"] != digest(Path(root) / "plan.json"):
        raise RuntimeError("the full nine-method GPU smoke test must pass first")
    pending = [(seed, p) for seed in manifest["seeds"] for p in manifest["prompts"]
               if not valid_record(sample_dir(root, method, seed, p["id"]),
                                   sample_identity(root, method, seed, p), deep=True)]
    if pending:
        (Path(root) / "runs" / method / "summary.json").unlink(missing_ok=True)
        handle = load_handle(plan, method)
        try:
            for seed, p in pending:
                directory = sample_dir(root, method, seed, p["id"])
                (directory / "score.json").unlink(missing_ok=True)
                started = time.monotonic()
                image, trace = capture(handle, p, seed)
                if method == "cfg":
                    reference = trace
                else:
                    reference_dir = sample_dir(root, "cfg", seed, p["id"])
                    if not valid_record(reference_dir, sample_identity(root, "cfg", seed, p), deep=True):
                        raise RuntimeError("complete CFG reference is required before alternative methods")
                    reference = load_tensor(reference_dir / "trajectory.pt")
                if trace["initial_latent_sha256"] != reference["initial_latent_sha256"]:
                    raise RuntimeError("methods did not start from identical noise")
                if method == "cfg":
                    replay = {**trace, "mode": "cfg_replay"}
                else:
                    _, replay = capture(handle, p, seed, reference=reference)
                if not all(torch.equal(a, b) for a, b in zip(replay["latents"], reference["latents"])):
                    raise RuntimeError("replay states differ from CFG")
                save_image(image, directory / "image.png")
                save_tensor(directory / "trajectory.pt", trace)
                save_tensor(directory / "replay.pt", replay)
                files = {name: {"size": (directory / name).stat().st_size,
                                "sha256": digest(directory / name)}
                         for name in ("image.png", "trajectory.pt", "replay.pt")}
                write_json(directory / "record.json", {
                    "identity": sample_identity(root, method, seed, p), "files": files,
                    "steps": 30, "snapshots": list(SNAPSHOTS),
                    "seconds": time.monotonic() - started,
                    "initial_latent_sha256": trace["initial_latent_sha256"]})
                del trace, replay, reference, image
                print("GENERATED", method, seed, p["id"], flush=True)
        finally:
            handle.close()
    # This gate is intentionally BEFORE loading or starting the DPG evaluator.
    for seed in manifest["seeds"]:
        for p in manifest["prompts"]:
            directory = sample_dir(root, method, seed, p["id"])
            if not valid_record(directory, sample_identity(root, method, seed, p), deep=True):
                raise RuntimeError("generation or representation collection is incomplete; no DPG validation")
            with Image.open(directory / "image.png") as image:
                image.load()
                if image.format != "PNG" or image.size != (1024, 1024):
                    raise RuntimeError("invalid generated PNG; no DPG validation")
    evaluate(root, method, manifest, plan)


def evaluate(root, method, manifest, plan):
    from cfgbench.benchmarks.base import GenItem, PromptSpec
    from cfgbench.benchmarks.dpg import DPGAdapter
    adapter, scores = DPGAdapter(), []
    for seed in manifest["seeds"]:
        pending = []
        for p in manifest["prompts"]:
            directory = sample_dir(root, method, seed, p["id"])
            path = directory / "score.json"
            valid = False
            try:
                value = json.loads(path.read_text())
                checked_score(value["dpg"])
                record = json.loads((directory / "record.json").read_text())
                valid = (value["identity"] == sample_identity(root, method, seed, p)
                         and value["image_sha256"] == record["files"]["image.png"]["sha256"])
            except (OSError, ValueError, KeyError, TypeError):
                pass
            if not valid:
                pending.append(GenItem(p["id"], PromptSpec(p["id"], p["text"], "dpg"),
                                       directory / "image.png", path, 0))
        if pending:
            work = Path(root) / "evalwork" / method / f"seed{seed}-{uuid.uuid4().hex}"
            values = adapter.evaluate(pending, work)
            by_id = {p["id"]: p for p in manifest["prompts"]}
            for item in pending:
                value = checked_score(values[item.item_id]["dpg"])
                write_json(item.sidecar_path, {"identity": sample_identity(root, method, seed, by_id[item.item_id]),
                                               "dpg": value, "image_sha256": digest(item.image_path)})
        for p in manifest["prompts"]:
            directory = sample_dir(root, method, seed, p["id"])
            score = json.loads((directory / "score.json").read_text())
            if score["image_sha256"] != json.loads((directory / "record.json").read_text())["files"]["image.png"]["sha256"]:
                raise RuntimeError("score does not refer to the generated PNG")
            scores.append({"id": p["id"], "group": p["group"], "seed": seed,
                           "dpg": checked_score(score["dpg"])})
    write_json(Path(root) / "runs" / method / "summary.json", {
        "plan_sha256": digest(Path(root) / "plan.json"), "method": method,
        "n": len(scores), "dpg": statistics.mean(p["dpg"] for p in scores), "scores": scores})
    print("COMPLETED", method, len(scores), flush=True)


def complete_method(root, method, manifest, deep=False):
    """Require all image/trace commits and all matching numeric scores, not a stale summary."""
    try:
        summary = json.loads((Path(root) / "runs" / method / "summary.json").read_text())
        if summary["plan_sha256"] != digest(Path(root) / "plan.json") or summary["n"] != 24:
            return False
        for seed in manifest["seeds"]:
            for p in manifest["prompts"]:
                directory = sample_dir(root, method, seed, p["id"])
                identity = sample_identity(root, method, seed, p)
                if not valid_record(directory, identity, deep=deep): return False
                score = json.loads((directory / "score.json").read_text())
                checked_score(score["dpg"])
                record = json.loads((directory / "record.json").read_text())
                if (score["identity"] != identity or score["image_sha256"] !=
                        record["files"]["image.png"]["sha256"]): return False
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False


def submit(root, stage, retry=False):
    manifest, _ = read_study(root)
    root = Path(root).resolve()
    (root / "logs").mkdir(parents=True, exist_ok=True)
    index_path = root / "jobs.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {"jobs": []}
    plan_hash = digest(root / "plan.json")
    if any(j["plan_sha256"] != plan_hash for j in index["jobs"]):
        raise ValueError("jobs belong to a different frozen study")
    if stage == "smoke":
        names = ["smoke"]
    elif stage == "report":
        if not all(complete_method(root, m, manifest) for m in METHODS):
            raise RuntimeError("all method outputs and scores must be complete before reporting")
        names = ["report"]
    else:
        result = json.loads((root / "smoke.json").read_text())
        if not result["passed"] or result["plan_sha256"] != digest(root / "plan.json"):
            raise RuntimeError("GPU smoke must pass before submitting the main pilot")
        names = list(METHODS)
    cfg_job = None
    for name in names:
        previous = [j for j in index["jobs"] if j["name"] == name]
        if name in METHODS and complete_method(root, name, manifest, deep=retry):
            continue
        if previous and not retry:
            if name == "cfg": cfg_job = previous[-1]["id"]
            continue
        if previous and retry:
            queue = subprocess.run(["squeue", "-h", "-j", previous[-1]["id"], "-o", "%T|%r"],
                                   text=True, capture_output=True)
            if queue.returncode and "Invalid job id" not in queue.stderr:
                raise RuntimeError(queue.stderr)
            active = queue.stdout.strip()
            if active:
                state, reason = active.split("|", 1)
                orphan = (state == "PENDING" and name in METHODS and name != "cfg"
                          and (reason == "DependencyNeverSatisfied" or
                               (reason == "Dependency" and previous[-1].get("cfg_dependency") != cfg_job)))
                if orphan:
                    subprocess.run(["scancel", previous[-1]["id"]], check=True)
                else:
                    if name == "cfg": cfg_job = previous[-1]["id"]
                    print("ALREADY ACTIVE", name, previous[-1]["id"], flush=True)
                    continue
        command = ["sbatch", "--parsable", f"--chdir={REPO_ROOT}", f"--job-name=flux-repr-{name}",
                   f"--output={root / 'logs' / (name + '-%j.out')}",
                   f"--export=ALL,FLUX_REPR_CODE={REPO_ROOT},FLUX_REPR_OUTPUT={root}"]
        if name not in ("cfg", "smoke") and cfg_job is not None:
            command.append(f"--dependency=afterok:{cfg_job}")
        command += [str(Path(__file__).with_suffix(".sbatch")), name]
        job_id = subprocess.check_output(command, text=True).strip().split(";")[0]
        if not job_id.isdigit():
            raise RuntimeError(f"unrecognized sbatch response: {job_id}")
        index["jobs"].append({"name": name, "id": job_id, "plan_sha256": plan_hash,
                              "cfg_dependency": cfg_job if name not in ("cfg", "smoke", "report") else None})
        write_json(index_path, index)
        if name == "cfg": cfg_job = job_id
        print("SUBMITTED", name, job_id, flush=True)


def status(root, deep=False):
    manifest, plan = read_study(root)
    result = {}
    for method in METHODS:
        good, scored = 0, 0
        for seed in manifest["seeds"]:
            for p in manifest["prompts"]:
                directory = sample_dir(root, method, seed, p["id"])
                identity = sample_identity(root, method, seed, p)
                if valid_record(directory, identity, deep=deep):
                    good += 1
                    try:
                        s = json.loads((directory / "score.json").read_text())
                        checked_score(s["dpg"])
                        record = json.loads((directory / "record.json").read_text())
                        if s["identity"] == identity and s["image_sha256"] == record["files"]["image.png"]["sha256"]:
                            scored += 1
                    except (OSError, ValueError, KeyError):
                        pass
        result[method] = {"generated_and_traced": good, "scored": scored}
    write_json(Path(root) / "status.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return all(row["generated_and_traced"] == row["scored"] == 24 for row in result.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "smoke", "run", "submit", "status", "report"))
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--source-manifest", type=Path)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--stage", choices=("smoke", "main", "report"), default="main")
    parser.add_argument("--retry", action="store_true")
    parser.add_argument("--deep", action="store_true")
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.output_root, args.source_manifest, args.source_root, args.model_path)
    elif args.command == "smoke": smoke(args.output_root)
    elif args.command == "run": run_method(args.output_root, args.method)
    elif args.command == "submit": submit(args.output_root, args.stage, args.retry)
    elif args.command == "status": raise SystemExit(0 if status(args.output_root, args.deep) else 1)
    else:
        if not status(args.output_root, deep=True):
            raise RuntimeError("cannot report an incomplete pilot")
        from flux_repr_report import report
        report(args.output_root)


if __name__ == "__main__":
    main()

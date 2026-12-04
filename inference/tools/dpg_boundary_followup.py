"""One further 25% step beyond each non-current winner, using the native existing DPG runners."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import statistics
import subprocess
from pathlib import Path

from flux_dpg100_individual import REPO_ROOT
from sana_dpg100 import _read_manifest, _valid_image, _valid_score, _write_json
from make_dpg100_comparison_tiles import load_runs, coefficient


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def files():
    selected = [REPO_ROOT / "tools" / name for name in (
        "dpg_boundary_followup.py", "dpg_boundary_followup.sbatch", "flux_dpg100_individual.py",
        "sana_dpg100.py", "make_dpg100_comparison_tiles.py")]
    selected += list((REPO_ROOT / "pipelines/flux2_klein_base").glob("*.py"))
    selected += list((REPO_ROOT / "pipelines/sana").glob("*.py"))
    selected += list((REPO_ROOT / "configs/sana").glob("*.yaml"))
    selected += [REPO_ROOT / "cfgbench/models/diffusers_adapter.py",
                 REPO_ROOT / "cfgbench/benchmarks/dpg.py", REPO_ROOT / "cfgbench/benchmarks/dpg_runner.py"]
    return {str(path.relative_to(REPO_ROOT)): digest(path) for path in sorted(set(selected))}


def next_point(method, model, current, group, scores):
    current_score = statistics.mean(scores[current["source_run"]].values())
    best = max(group, key=lambda row: statistics.mean(scores[row["source_run"]].values()))
    best_score = statistics.mean(scores[best["source_run"]].values())
    if best_score <= current_score + 1e-12:
        return None
    baseline = coefficient(method, model, current["settings"])
    edge = coefficient(method, model, best["settings"])
    if edge == baseline:
        return None
    value = round(edge * (1.25 if edge > baseline else .75), 6)
    settings = copy.deepcopy(best["settings"])
    if model == "sana" and method == "cfgpp":
        settings["params"]["cfgpp_w"] = value
    else:
        settings["guidance_scale"] = value
    return {"model": model, "method": method,
            "variant": "extend_plus25" if edge > baseline else "extend_minus25",
            "current_coefficient": baseline, "current_dpg": current_score,
            "best_coefficient": edge, "best_dpg": best_score, "coefficient": value,
            "source_run": best["source_run"], "settings": settings,
            "pipeline": f"pipelines.flux2_klein_base.{method}" if model == "flux" else f"pipelines.sana.{method}"}


def freeze(args):
    manifest = _read_manifest(args.manifest)
    runs, scores = load_runs(args, manifest["prompts"])
    selected, comparisons = [], []
    for method, columns in runs.items():
        for k, model in enumerate(("flux", "sana")):
            group = [row for row in columns[k*3:k*3+3] if row["source_run"]]
            current = columns[k*3+1]
            row = next_point(method, model, current, group, scores)
            comparisons.append({"method": method, "model": model,
                                "current": coefficient(method, model, current["settings"]),
                                "points": [{"coefficient": coefficient(method, model, r["settings"]),
                                            "dpg": statistics.mean(scores[r["source_run"]].values()),
                                            "source": r["source_run"], "settings": r["settings"],
                                            "run_sha256": digest(Path(r["source_run"]) / "run.json"),
                                            "summary_sha256": digest(Path(r["source_run"]) / "summary.json")}
                                           for r in group]})
            if row is not None:
                selected.append(row)
    ids = [p["id"] for p in manifest["prompts"]]
    models = {"flux": str(args.flux_model.resolve()), "sana": str(args.sana_model.resolve())}
    for path in models.values():
        if not (Path(path) / "model_index.json").is_file(): raise FileNotFoundError(path)
    plan = {"study": "dpg_boundary_followup_20261030", "seed": 0,
            "prompt_manifest_sha256": digest(args.manifest), "manifest": str(args.manifest.resolve()),
            "prompt_ids": ids, "models": models, "runs": selected,
            "comparisons": comparisons, "source_sha256": files(),
            "step_rule": "25% farther from the selected current point, multiplicatively from the best completed point; ties with current are skipped"}
    path = args.output_root / "plan.json"
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError("existing follow-up plan differs")
    _write_json(path, plan)
    for row in selected:
        print(json.dumps({key: row[key] for key in ("model", "method", "current_coefficient",
                          "current_dpg", "best_coefficient", "best_dpg", "coefficient")}), flush=True)
    print("FROZEN", len(selected), "new runs", flush=True)


def read_plan(root):
    plan = json.loads((Path(root) / "plan.json").read_text())
    if plan["source_sha256"] != files() or digest(plan["manifest"]) != plan["prompt_manifest_sha256"]:
        raise ValueError("follow-up code or manifest differs from frozen plan")
    if len(plan["prompt_ids"]) != 100 or len(set(plan["prompt_ids"])) != 100:
        raise ValueError("expected the same 100 unique DPG prompts")
    return plan


def run(root, model, method):
    plan = read_plan(root)
    entry = next(row for row in plan["runs"] if row["model"] == model and row["method"] == method)
    output = Path(root) / model
    metadata = output / method / entry["variant"] / "followup.json"
    identity = {"plan_sha256": digest(Path(root) / "plan.json"), "entry": entry}
    if metadata.exists() and json.loads(metadata.read_text()) != identity:
        raise ValueError("existing follow-up sample has different provenance")
    _write_json(metadata, identity)
    if model == "sana":
        from sana_dpg100 import run as native_run
        native_run(method, entry["variant"], plan["manifest"], plan["models"][model], output,
                   settings_override=entry["settings"])
    else:
        import flux_dpg100_individual as native
        adapter_plan = {"model_path": plan["models"][model], "torch_dtype": "float16", "seed": 0,
                        "prompt_manifest_sha256": plan["prompt_manifest_sha256"],
                        "prompt_ids": plan["prompt_ids"], "runs": [entry]}
        original_read_plan = native.read_plan
        def frozen_override(manifest_path, plan_path):
            verified = read_plan(root)
            if (Path(plan_path).resolve() != (Path(root) / "plan.json").resolve()
                    or digest(manifest_path) != verified["prompt_manifest_sha256"]):
                raise ValueError("wrong follow-up plan or prompt manifest")
            return adapter_plan
        # Only the frozen plan loader is substituted in this private worker process.
        # Native generation, processors, image checks and DPG evaluation are called unchanged.
        native.read_plan = frozen_override
        try:
            native.run(method, entry["variant"], plan["manifest"], Path(root) / "plan.json", output)
        finally:
            native.read_plan = original_read_plan


def complete(root, entry, plan, verify_images=False):
    path = Path(root) / entry["model"] / entry["method"] / entry["variant"]
    try:
        config = json.loads((path / "run.json").read_text())
        summary = json.loads((path / "summary.json").read_text())
        if (config["settings"] != entry["settings"] or config["prompt_ids"] != plan["prompt_ids"]
                or config["prompt_manifest_sha256"] != plan["prompt_manifest_sha256"]
                or summary["n"] != 100 or summary["settings"] != entry["settings"]): return False
        values = []
        for pid in plan["prompt_ids"]:
            if not _valid_score(path / "scores" / f"{pid}.json"): return False
            score = json.loads((path / "scores" / f"{pid}.json").read_text())
            if score["id"] != pid or type(score["dpg"]) not in (int, float): return False
            values.append(score["dpg"])
            image = path / "images" / f"{pid}.png"
            if not image.is_file() or (verify_images and not _valid_image(image, (1024,1024))): return False
        if not math.isclose(statistics.mean(values), summary["overall"]["dpg"], abs_tol=1e-12): return False
        return True
    except (OSError, KeyError, ValueError):
        return False


def submit(root, walltime, retry=False):
    root = Path(root).resolve()
    plan = read_plan(root)
    jobs_path = root / "jobs.json"
    index = json.loads(jobs_path.read_text()) if jobs_path.exists() else {"jobs": []}
    if any(job["plan_sha256"] != digest(root / 'plan.json') for job in index["jobs"]):
        raise ValueError('existing jobs belong to a different follow-up plan')
    for entry in plan["runs"]:
        name = f"{entry['model']}-{entry['method']}"
        previous = [job for job in index["jobs"] if job["name"] == name]
        if complete(root, entry, plan, verify_images=retry): continue
        if previous:
            if not retry: continue
            result = subprocess.run(["squeue", "-h", "-j", previous[-1]["id"], "-o", "%T"],
                                    text=True, capture_output=True)
            if result.stdout.strip(): continue
            if result.returncode and "Invalid job id" not in result.stderr: raise RuntimeError(result.stderr)
        (root / "logs").mkdir(parents=True, exist_ok=True)
        command = ["sbatch", "--parsable", f"--chdir={REPO_ROOT}", f"--time={walltime}", "--nice=1000",
                   f"--job-name=dpg-edge-{name}", f"--output={root / 'logs' / (name+'-%j.out')}",
                   f"--export=ALL,DPG_EDGE_CODE={REPO_ROOT},DPG_EDGE_OUTPUT={root}",
                   str(Path(__file__).with_suffix('.sbatch')), entry["model"], entry["method"]]
        job = subprocess.check_output(command, text=True).strip().split(';')[0]
        if not job.isdigit(): raise RuntimeError(f"invalid sbatch response: {job}")
        index["jobs"].append({"id": job, "name": name, "entry": entry,
                              "plan_sha256": digest(root / "plan.json"), "walltime": walltime})
        _write_json(jobs_path, index)
        print("SUBMITTED", name, job, flush=True)


def status(root, strict=False):
    plan = read_plan(root)
    results = []
    for entry in plan["runs"]:
        path = Path(root) / entry["model"] / entry["method"] / entry["variant"]
        finished = complete(root, entry, plan, verify_images=strict)
        row = {"model": entry["model"], "method": entry["method"], "coefficient": entry["coefficient"],
               "complete": finished, "png": len(list((path/'images').glob('*.png'))),
               "scores": len(list((path/'scores').glob('*.json'))), "dpg": None}
        if finished: row["dpg"] = json.loads((path/'summary.json').read_text())["overall"]["dpg"]
        results.append(row)
    _write_json(Path(root) / "status.json", results)
    print(json.dumps(results, indent=2), flush=True)
    return all(row["complete"] for row in results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('freeze','run','submit','status'))
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--manifest', type=Path)
    for name in ('flux-root','sana-root','followup-root','pag-root','flux-model','sana-model'):
        parser.add_argument('--'+name, type=Path)
    parser.add_argument('--model', choices=('flux','sana'))
    parser.add_argument('--method')
    parser.add_argument('--walltime', default='02:00:00')
    parser.add_argument('--retry', action='store_true')
    parser.add_argument('--strict', action='store_true')
    args=parser.parse_args()
    if args.command=='freeze': freeze(args)
    elif args.command=='run': run(args.output_root,args.model,args.method)
    elif args.command=='submit': submit(args.output_root,args.walltime,args.retry)
    else: raise SystemExit(0 if status(args.output_root,args.strict) else 1)


if __name__=='__main__': main()

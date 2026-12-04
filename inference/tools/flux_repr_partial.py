"""Read-only analysis of committed pilot samples; writes only to an explicit separate folder."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def paired(a, b):
    """Resample independent prompts; caller averages repeated seeds first."""
    import numpy as np
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape or a.ndim != 1 or not len(a):
        raise ValueError("unpaired or empty scores")
    delta = b - a
    rng = np.random.default_rng(0)
    samples = delta[rng.integers(len(delta), size=(10000, len(delta)))].mean(axis=1)
    lo, hi = np.quantile(samples, [.025, .975])
    return {"n_prompts": len(a), "a": float(a.mean()), "b": float(b.mean()),
            "delta": float(delta.mean()), "ci95": [float(lo), float(hi)],
            "better": int((delta > 1e-10).sum()), "worse": int((delta < -1e-10).sum()),
            "tie": int((abs(delta) <= 1e-10).sum())}


def checked_scores(path, ids):
    config, summary = read(path / "run.json"), read(path / "summary.json")
    if set(config["prompt_ids"]) != set(ids) or summary["n"] != len(ids):
        raise ValueError(f"wrong prompt coverage: {path}")
    values = []
    for pid in ids:
        score = read(path / "scores" / f"{pid}.json")
        if score["id"] != pid or not 0 <= score["dpg"] <= 1 or not math.isfinite(score["dpg"]):
            raise ValueError(f"invalid score: {path}/{pid}")
        values.append(score["dpg"])
    if not math.isclose(statistics.mean(values), summary["overall"]["dpg"], abs_tol=1e-12):
        raise ValueError(f"summary does not match individual scores: {path}")
    return config, values


def boundary_analysis(root, output):
    from flux_repr_report import write_csv
    plan = read(root / "plan.json")
    ids, result, rows = plan["prompt_ids"], [], []
    for entry in plan["runs"]:
        path = root / entry["model"] / entry["method"] / entry["variant"]
        if not (path / "summary.json").is_file():
            continue
        old = Path(entry["source_run"])
        locations = {"current": old.parent / "current", "previous_best": old, "extension": path}
        arrays, settings, provenance = {}, {}, {}
        for label, source in locations.items():
            config, arrays[label] = checked_scores(source, ids)
            settings[label] = config["settings"]
            provenance[label] = {"path": str(source), "summary_sha256": digest(source / "summary.json"),
                                 "run_sha256": digest(source / "run.json"),
                                 "score_sha256": {pid: digest(source / "scores" / f"{pid}.json") for pid in ids}}
        common = [{k: v for k, v in x.items() if k != "guidance_scale"} for x in settings.values()]
        if any(x != common[0] for x in common[1:]):
            raise ValueError("non-guidance settings differ")
        manifests = [read(p / "run.json")["prompt_manifest_sha256"] for p in locations.values()]
        if len(set(manifests)) != 1 or manifests[0] != plan["prompt_manifest_sha256"]:
            raise ValueError("different prompt manifest")
        item = {"model": entry["model"], "method": entry["method"],
                "coefficients": {label: values["guidance_scale"] for label, values in settings.items()},
                "means": {label: statistics.mean(values) for label, values in arrays.items()},
                "extension_vs_best": paired(arrays["previous_best"], arrays["extension"]),
                "extension_vs_current": paired(arrays["current"], arrays["extension"]),
                "provenance": provenance}
        result.append(item)
        for i, pid in enumerate(ids):
            rows.append({"model": entry["model"], "method": entry["method"], "id": pid,
                         **{label: values[i] for label, values in arrays.items()}})
    write_csv(output / "boundary_scores.csv", rows)
    save(output / "boundary.json", result)
    return result


def committed(directory, identity):
    record_path = directory / "record.json"
    if not record_path.is_file():
        return False
    r = read(record_path)
    if r["identity"] != identity or r["steps"] != 30 or r["snapshots"] != [1, 3, 8, 15, 23, 30]:
        raise ValueError(f"incorrect committed identity: {directory}")
    if set(r["files"]) != {"image.png", "trajectory.pt", "replay.pt"}:
        raise ValueError(f"unexpected committed files: {directory}")
    for name, meta in r["files"].items():
        p = directory / name
        if p.stat().st_size != meta["size"] or digest(p) != meta["sha256"]:
            raise ValueError(f"committed data corrupt: {p}")
    return r


def pilot_analysis(root, output):
    import torch
    from flux_repr_report import LABELS, cosine, difference, metrics_for, write_csv
    manifest = read(root / "manifest.json")
    if read(root / "plan.json")["manifest_sha256"] != digest(root / "manifest.json"):
        raise ValueError("manifest differs from frozen prompt groups and seeds")
    plan_hash = digest(root / "plan.json")
    representation_rows, update_rows, scores, coverage, sanity = [], [], [], [], []
    for method in LABELS:
        coverage.append({"method": method, "completed": 0, "scored": 0, "samples": []})
    for prompt in manifest["prompts"]:
        for seed in manifest["seeds"]:
            reference_dir = root / "runs" / "cfg" / f"seed{seed}" / prompt["id"]
            reference = None
            for c in coverage:
                method = c["method"]
                directory = root / "runs" / method / f"seed{seed}" / prompt["id"]
                identity = {"plan_sha256": plan_hash, "method": method, "seed": seed,
                            "prompt_id": prompt["id"], "text_sha256":
                            hashlib.sha256(prompt["text"].encode()).hexdigest()}
                record = committed(directory, identity)
                if not record:
                    continue
                if reference is None:
                    reference_identity = {**identity, "method": "cfg"}
                    if not committed(reference_dir, reference_identity):
                        raise ValueError("committed CFG reference is required")
                    reference = torch.load(reference_dir / "trajectory.pt", map_location="cpu", weights_only=False)
                trace = reference if method == "cfg" else torch.load(directory / "trajectory.pt", map_location="cpu", weights_only=False)
                replay = torch.load(directory / "replay.pt", map_location="cpu", weights_only=False)
                c["completed"] += 1
                c["samples"].append({"id": prompt["id"], "seed": seed, "group": prompt["group"],
                                       "record_sha256": digest(directory / "record.json")})
                if not torch.equal(trace["latents"][0], reference["latents"][0]):
                    raise ValueError("different initial noise")
                if not all(torch.equal(a, b) for a, b in zip(replay["latents"], reference["latents"])):
                    raise ValueError("replay did not preserve CFG states")
                for mode, payload in (("trajectory", trace), ("cfg_replay", replay)):
                    if len(payload["latents"]) != 31 or len(payload["steps"]) != 30:
                        raise ValueError("incomplete trace")
                    if [r["timestep"] for r in payload["steps"]] != [r["timestep"] for r in reference["steps"]]:
                        raise ValueError("different timestep schedules")
                    rows = metrics_for(payload, reference, method, seed, prompt, mode)
                    representation_rows.extend(rows)
                    if mode == "cfg_replay":
                        values = [r["repr_relative_l2"] for r in rows if r["branch"] in ("cond", "uncond")]
                        sanity.append({"method": method, "id": prompt["id"], "seed": seed,
                                       "max_clean_l2": max(values)})
                for i, stats in enumerate(trace["steps"]):
                    delta = trace["latents"][i + 1].float() - trace["latents"][i].float()
                    ref_delta = reference["latents"][i + 1].float() - reference["latents"][i].float()
                    distance, _ = difference(trace["latents"][i + 1], reference["latents"][i + 1])
                    ref_rms = float(ref_delta.square().mean().sqrt())
                    update_rows.append({"method": method, "id": prompt["id"], "seed": seed, "group": prompt["group"],
                                        **stats, "update_cosine_cfg": cosine(delta, ref_delta),
                                        "update_rms_ratio_cfg": stats["update_rms"] / ref_rms if ref_rms > 1e-20 else None,
                                        "latent_l2_after_step": distance})
                score_path = directory / "score.json"
                if score_path.is_file():
                    score = read(score_path)
                    if (score["identity"] != identity or score["image_sha256"] != record["files"]["image.png"]["sha256"]
                            or not math.isfinite(score["dpg"]) or not 0 <= score["dpg"] <= 1):
                        raise ValueError("score does not belong to image")
                    scores.append({"method": method, "id": prompt["id"], "seed": seed,
                                   "group": prompt["group"], "dpg": score["dpg"]})
                    c["scored"] += 1
                del trace, replay
            del reference
            print("ANALYSED", prompt["id"], seed, flush=True)
    if max(x["max_clean_l2"] for x in sanity) > 1e-4:
        raise ValueError("shared-input clean-branch mismatch; cannot interpret")
    write_csv(output / "representations.csv", representation_rows)
    write_csv(output / "updates.csv", update_rows)
    write_csv(output / "pilot_scores.csv", scores)
    save(output / "coverage.json", coverage)
    save(output / "shared_input_sanity.json", sanity)
    comparisons = {}
    per_prompt = []
    indexed = {(r["method"], r["id"], r["seed"]): r["dpg"] for r in scores}
    # A quality comparison requires both complete methods, including both seeds of every prompt.
    if all(x["scored"] == 24 for x in coverage if x["method"] in ("cfg", "cfgpp")):
        for prompt in manifest["prompts"]:
            values = {m: statistics.mean(indexed[(m, prompt["id"], s)] for s in manifest["seeds"])
                      for m in ("cfg", "cfgpp")}
            per_prompt.append({"id": prompt["id"], "group": prompt["group"], **values,
                               "delta": values["cfgpp"] - values["cfg"]})
        for group in ("random", "disagreement"):
            subset = [p for p in per_prompt if p["group"] == group]
            comparisons[group] = paired([p["cfg"] for p in subset], [p["cfgpp"] for p in subset])
        write_csv(output / "pilot_prompt_means.csv", per_prompt)
    def mechanism(method, pairs=None):
        own = [r for r in representation_rows if r["method"] == method and r["mode"] == "trajectory"
               and r["group"] == "random" and r["branch"] == "cond"
               and (pairs is None or (r["id"], r["seed"]) in pairs)]
        updates = [r for r in update_rows if r["method"] == method and r["group"] == "random"
                   and (pairs is None or (r["id"], r["seed"]) in pairs)]
        if not own:
            return None
        def mean_at(step, field):
            return statistics.mean(r[field] for r in own if r["step"] == step and r["layer"] == "s19")
        return {"n_random_images": len({(r["id"], r["seed"]) for r in own}),
                              "l2_s19_by_step": {str(s): mean_at(s, "repr_relative_l2") for s in (1, 3, 8, 15, 23, 30)},
                              "cosine_s19_step30": mean_at(30, "repr_cosine"),
                              "mean_update_cosine": statistics.mean(r["update_cosine_cfg"] for r in updates if r["update_cosine_cfg"] is not None),
                              "final_latent_l2": statistics.mean(r["latent_l2_after_step"] for r in updates if r["step"] == 30),
                              "update_rms_ratio_step1": statistics.mean(r["update_rms_ratio_cfg"] for r in updates if r["step"] == 1 and r["update_rms_ratio_cfg"] is not None),
                              "max_replay_clean_l2": max(r["max_clean_l2"] for r in sanity if r["method"] == method)}
    mechanisms = {c["method"]: mechanism(c["method"]) for c in coverage if c["completed"]}
    pairs_by_method = {c["method"]: {(s["id"], s["seed"]) for s in c["samples"] if s["group"] == "random"}
                       for c in coverage if c["completed"]}
    common_pairs = set.intersection(*pairs_by_method.values())
    common_mechanisms = {m: mechanism(m, common_pairs) for m in pairs_by_method} if common_pairs else {}
    summary = {"plan_sha256": plan_hash, "analysis_code_sha256": digest(__file__),
               "coverage": [{k: v for k, v in c.items() if k != "samples"} for c in coverage],
               "quality_cfgpp_vs_cfg": comparisons, "mechanisms": mechanisms,
               "common_random_samples": [{"id": pid, "seed": seed} for pid, seed in sorted(common_pairs)],
               "mechanisms_on_common_random_samples": common_mechanisms,
               "max_replay_clean_l2": max(x["max_clean_l2"] for x in sanity),
               "limitations": ["Only CFG and CFG++ have complete scores; partial methods are not quality-ranked.",
                               "Prompt is the bootstrap unit after averaging seeds; random and selected prompts are separate.",
                               "Intervals are exploratory, unadjusted for selection or multiple comparisons.",
                               "Different guidance coefficients confound method and coefficient effects.",
                               "Only prediction-level methods have completed traces; no attention-perturbation conclusion is available."]}
    save(output / "pilot_summary.json", summary)
    return representation_rows, update_rows, summary


def plots(output, rows, updates, boundary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from flux_repr_observer import LAYERS, SNAPSHOTS
    fig, axes = plt.subplots(1, 2, figsize=(10, 8), constrained_layout=True)
    matrices = []
    for mode in ("trajectory", "cfg_replay"):
        selected = [r for r in rows if r["method"] == "cfgpp" and r["group"] == "random"
                    and r["branch"] == "cond" and r["mode"] == mode]
        matrix = np.array([[statistics.mean(r["repr_relative_l2"] for r in selected if r["layer"] == layer and r["step"] == step)
                            for step in SNAPSHOTS] for layer in LAYERS])
        matrices.append(matrix)
    vmax = max(float(m.max()) for m in matrices) or 1
    for ax, mode, matrix in zip(axes, ("trajectory", "cfg_replay"), matrices):
        shown = ax.imshow(matrix, aspect="auto", cmap="magma", vmin=0, vmax=vmax)
        ax.set_xticks(range(len(SNAPSHOTS)), SNAPSHOTS)
        ax.set_yticks(range(len(LAYERS)), LAYERS, fontsize=8)
        ax.set(xlabel="Sampling step", title="Own trajectory" if mode == "trajectory" else "Shared CFG path")
    fig.colorbar(shown, ax=list(axes), label="Relative L2 vs CFG (same colour scale)")
    fig.suptitle("CFG++ vs CFG: 8 random prompts, 2 seeds; 8x8 pooled features")
    for ext in ("png", "pdf"): fig.savefig(output / f"cfgpp_representations.{ext}", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    for field, label, ax in zip(("update_cosine_cfg", "update_rms_ratio_cfg", "latent_l2_after_step"),
                               ("Update cosine vs CFG", "Update RMS / CFG", "Latent relative L2 after step"), axes):
        for method, color in (("cfg", "0.4"), ("cfgpp", "tab:blue")):
            selected = [r for r in updates if r["method"] == method and r["group"] == "random"]
            ax.plot(range(1, 31), [statistics.mean(r[field] for r in selected if r["step"] == s and r[field] is not None)
                                 for s in range(1, 31)], label=method.upper(), color=color)
        ax.set(xlabel="Sampling step", ylabel=label)
        ax.grid(alpha=.2)
    axes[0].legend()
    for ext in ("png", "pdf"): fig.savefig(output / f"cfgpp_updates.{ext}", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for ax, field, label in zip(axes, ("text_attention_mass_delta", "word_attention_l1"),
                               ("Change in attention mass to all text keys", "Mean absolute change in selected phrase maps")):
        for mode in ("trajectory", "cfg_replay"):
            data = [r for r in rows if r["method"] == "cfgpp" and r["group"] == "random"
                    and r["branch"] == "cond" and r["mode"] == mode]
            ax.plot(SNAPSHOTS, [statistics.mean(r[field] for r in data if r["step"] == s and r[field] is not None)
                               for s in SNAPSHOTS], marker="o", label=mode)
        ax.set(xlabel="Sampling step", ylabel=label)
        ax.grid(alpha=.2)
    axes[0].legend()
    fig.suptitle("CFG++ attention vs CFG: average over measured blocks / 8 random prompts / 2 seeds")
    for ext in ("png", "pdf"): fig.savefig(output / f"cfgpp_attention.{ext}", dpi=160)
    plt.close(fig)
    if not boundary:
        return
    fig, axes = plt.subplots(1, len(boundary), figsize=(12, 4), constrained_layout=True)
    for ax, item in zip(np.atleast_1d(axes), boundary):
        labels = ("current", "previous_best", "extension")
        x = [item["coefficients"][k] for k in labels]
        y = [100 * item["means"][k] for k in labels]
        ax.plot(x, y, marker="o")
        for a, b in zip(x, y): ax.annotate(f"{b:.2f}", (a, b), xytext=(0, 8), textcoords="offset points", ha="center")
        ax.set(title=item["method"].upper(), xlabel="Guidance coefficient", ylabel="DPG x 100")
        ax.grid(alpha=.2)
    fig.suptitle("FLUX.2 [klein] 4B: completed extensions, identical 100 prompts / seed 0")
    for ext in ("png", "pdf"): fig.savefig(output / f"boundary_scales.{ext}", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--boundary", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for original in [p.resolve() for p in (args.pilot, args.boundary) if p is not None]:
        if args.output.resolve().is_relative_to(original) or original.is_relative_to(args.output.resolve()):
            raise ValueError("partial analysis must use an unrelated output directory")
    args.output.mkdir(parents=True, exist_ok=False)
    import torch
    torch.set_num_threads(2)
    boundary = boundary_analysis(args.boundary, args.output) if args.boundary is not None else []
    rows, updates, summary = pilot_analysis(args.pilot, args.output)
    plots(args.output, rows, updates, boundary)
    print("PARTIAL_ANALYSIS_COMPLETE", json.dumps({"pilot": summary, "boundary":
          [{k: v for k, v in item.items() if k != "provenance"} for item in boundary]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

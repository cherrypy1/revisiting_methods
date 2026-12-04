"""Assemble two prompt sets using the latest selected FLUX and SANA settings."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import statistics
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


METHODS = {
    "cfg": "CFG", "cfgpp": "CFG++", "cfg0s": "CFG-Zero*", "apg": "APG",
    "tcfg": "TCFG", "pag": "PAG", "sag": "SAG", "seg": "SEG", "oseg": "OSEG",
}
SELECTED = {
    "low_mean": ["drawtext25", "localized21", "267", "diffusiondb16", "268"],
    "high_spread": ["diffusiondb22", "partiprompts297", "COCOval2014000000509270",
                    "partiprompts130", "posescript1"],
}
FLUX_SCALES = {"cfg": 7, "cfgpp": 1.2, "cfg0s": 7, "apg": 10, "tcfg": 12,
               "pag": 4.5, "sag": 5, "seg": 4, "oseg": 4}
SANA_SCALES = {"cfg": (3.15, 4.5, 5.85), "cfgpp": (0.7, 0.91, 1.092),
               "cfg0s": (3.15, 4.5, 5.85), "apg": (4.2, 6, 7.8),
               "tcfg": (6, 7.8, 9.36), "pag": (3.5, 4, None),
               "sag": (2.8, 4, 5.2), "seg": (2.8, 4, 5.2),
               "oseg": (2.45, 3.5, 4.55)}
SANA_PARAMS = {
    "cfg": {}, "cfgpp": {"cfgpp_w": 0.91},
    "cfg0s": {"use_zero_init": True, "zero_steps": 1},
    "apg": {"apg_eta": 0.0, "apg_step_radius": 40.0, "apg_momentum": -0.5},
    "tcfg": {"tcfg_rank": 1},
    "pag": {"ptb_scale": 0.5, "applied_layers": [8]},
    "sag": {"ptb_scale": 0.4, "sag_blur_sigma": 3.0, "applied_layers": [10]},
    "seg": {"ptb_scale": 2.0, "seg_blur_sigma": 10.0, "applied_layers": [10]},
    "oseg": {"ptb_scale": 0.7, "seg_blur_sigma": 5.0, "applied_layers": [10]},
}
FLUX_PARAMS = {
    "cfg": {}, "cfgpp": {},
    "cfg0s": {"use_cfg_zero_star": True, "use_zero_init": True, "zero_steps": 2},
    "apg": {"use_apg": True, "apg_eta": 0.0, "apg_step_radius": 0.0, "apg_momentum": -0.5},
    "tcfg": {"use_tcfg": True, "tcfg_rank": 1},
    "pag": {"pag_scale": 1.5, "pag_applied_layers": ["d4", "s1"]},
    "sag": {"sag_scale": 0.4, "sag_blur_sigma": 3.0, "sag_applied_layers": ["d0"]},
    "seg": {"seg_scale": 2.0, "seg_blur_sigma": 10.0, "seg_applied_layers": ["d4", "s2"]},
    "oseg": {"seg_scale": 0.0, "oseg_scale": 0.75, "seg_blur_sigma": 5.0,
             "seg_applied_layers": ["s2"]},
}
PROMPT_HASH = "2db8634aa3b1230fa56cd35a62532bd035927303d4a4d6fc55e2b19af456c87f"
CELL, PROMPT_WIDTH, SCORE_WIDTH = 320, 640, 520


def font(size, bold=False, mono=False):
    name = "DejaVuSansMono.ttf" if mono else (
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
    for path in (f"/usr/share/fonts/truetype/dejavu/{name}",
                 f"/usr/share/fonts/dejavu-sans-fonts/{name}", name):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    raise RuntimeError(f"readable font not found: {name}")


def wrap(draw, text, typeface, width):
    lines, current = [], ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        if draw.textbbox((0, 0), candidate, font=typeface)[2] <= width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
            if draw.textbbox((0, 0), word, font=typeface)[2] > width:
                raise ValueError(f"word does not fit: {word}")
    if current:
        lines.append(current)
    return lines


def coefficient(method, model, settings):
    if model == "sana" and method == "cfgpp":
        return settings["params"]["cfgpp_w"]
    return settings["guidance_scale"]


def load_runs(args, prompts):
    runs, scores = {}, {}
    ids = [p["id"] for p in prompts]
    for method in METHODS:
        paths = [args.flux_root / method / v for v in ("minus25", "current", "plus25")]
        sana = [args.sana_root / method / v for v in ("minus30", "current", "plus30")]
        if method == "cfg0s":
            sana = [args.followup_root / method / v for v in ("minus30", "current", "plus30")]
        elif method in ("cfgpp", "tcfg"):
            variant = "w_plus20" if method == "cfgpp" else "plus20"
            sana = [args.sana_root / method / "current",
                    args.sana_root / method / "plus30", args.followup_root / method / variant]
        elif method == "pag":
            sana = [args.pag_root / method / "cfg3p5_pag0p5",
                    args.pag_root / method / "cfg4_pag0p5", None]
        paths.extend(sana)
        runs[method] = []
        for i, path in enumerate(paths):
            model = "flux" if i < 3 else "sana"
            role = ("-25%", "current", "+25%", "lower", "current", "higher")[i]
            if path is None:
                runs[method].append({"model": model, "role": "unavailable", "source_run": None,
                                     "settings": {"params": SANA_PARAMS[method]}, "source_variant": None})
                continue
            config = json.loads((path / "run.json").read_text())
            summary = json.loads((path / "summary.json").read_text())
            if (config["method"] != method or config["seed"] != 0
                    or config["prompt_manifest_sha256"] != PROMPT_HASH
                    or config["prompt_ids"] != ids or summary["n"] != 100
                    or config["settings"] != summary["settings"]):
                raise ValueError(f"run does not match the experiment: {path}")
            if model == "flux" and config["pipeline"] != f"pipelines.flux2_klein_base.{method}":
                raise ValueError(f"not an individual FLUX pipeline: {path}")
            scale = coefficient(method, model, config["settings"])
            expected = (round(FLUX_SCALES[method] * (0.75, 1, 1.25)[i], 4)
                        if model == "flux" else SANA_SCALES[method][i - 3])
            if scale != expected:
                raise ValueError(f"unexpected coefficient in {path}: {scale}")
            settings = config["settings"]
            if model == "sana":
                params = dict(settings["params"])
                expected_params = dict(SANA_PARAMS[method])
                if method == "cfgpp":
                    params.pop("cfgpp_w")
                    expected_params.pop("cfgpp_w")
                    if settings["guidance_scale"] != 4.5:
                        raise ValueError("SANA CFG++ outer CFG must remain 4.5")
                if (config["steps"] != 20 or config["height"] != 1024
                        or config["width"] != 1024):
                    raise ValueError(f"unexpected SANA sampling settings: {path}")
            else:
                params = dict(settings)
                for key in ("guidance_scale", "num_inference_steps", "height", "width", "max_sequence_length"):
                    params.pop(key)
                expected_params = FLUX_PARAMS[method]
                if (settings["num_inference_steps"] != 30 or settings["height"] != 1024
                        or settings["width"] != 1024 or settings["max_sequence_length"] != 512):
                    raise ValueError(f"unexpected FLUX sampling settings: {path}")
            if params != expected_params:
                raise ValueError(f"not the latest fixed parameters for {method}/{model}: {path}")
            values = {}
            for pid in ids:
                data = json.loads((path / "scores" / f"{pid}.json").read_text())
                value = data["dpg"]
                if (data["id"] != pid or type(value) not in (int, float)
                        or not math.isfinite(value) or not 0 <= value <= 1):
                    raise ValueError(f"invalid score: {path}/{pid}")
                values[pid] = value
            if not math.isclose(statistics.mean(values.values()), summary["overall"]["dpg"], abs_tol=1e-12):
                raise ValueError(f"per-prompt scores do not match summary: {path}")
            scores[str(path)] = values
            runs[method].append({"model": model, "role": role, "source_run": str(path),
                                 "settings": config["settings"], "source_variant": config["variant"]})
        count = sum(c["source_run"] is not None for c in runs[method])
        print(f"loaded {method}: {count} runs; all latest parameters checked", flush=True)
    return runs, scores


def select(prompts, runs, scores):
    ranked = []
    for prompt in prompts:
        pid = prompt["id"]
        model_scores = [[], []]
        for columns in runs.values():
            for k in (0, 1):
                current = columns[k * 3 + 1]
                model_scores[k].append(scores[current["source_run"]][pid])
        spread = math.sqrt(statistics.mean(statistics.pvariance(v) for v in model_scores))
        ranked.append({**prompt, "mean": statistics.mean(model_scores[0] + model_scores[1]),
                       "spread": spread})
    by_id = {p["id"]: p for p in ranked}
    previous_ids = SELECTED["low_mean"] + SELECTED["high_spread"]
    previous = [{**by_id[pid], "group": "previous"} for pid in previous_ids]
    new = sorted((p for p in ranked if p["id"] not in previous_ids),
                 key=lambda p: (-p["spread"], p["id"]))[:10]
    return previous, [{**p, "group": "high_spread"} for p in new], ranked


def parameter_lines(method, column):
    if column["source_run"] is None:
        return ["not available", "PAG scale 0.5", "layers 8"]
    settings = column["settings"]
    p = settings.get("params", settings)
    lines = [column["role"], f"CFG {settings['guidance_scale']:g}"]
    if method == "cfgpp":
        lines[1] = (f"w {p['cfgpp_w']:g}" if column["model"] == "sana"
                    else f"CFG++ scale {settings['guidance_scale']:g}")
        if column["model"] == "sana":
            lines.append(f"outer CFG {settings['guidance_scale']:g}")
    elif method == "cfg0s":
        lines.append(f"zero steps {p['zero_steps']}")
    elif method == "apg":
        lines.extend((f"radius {p['apg_step_radius']:g}",
                      f"momentum {p['apg_momentum']:g}, eta {p['apg_eta']:g}"))
    elif method == "tcfg":
        lines.append(f"rank {p['tcfg_rank']}")
    elif method in ("pag", "sag", "seg", "oseg"):
        scale_key = "ptb_scale" if column["model"] == "sana" else f"{method}_scale"
        lines.append(f"{METHODS[method]} scale {p[scale_key]:g}")
        if method != "pag":
            sigma_key = "sag_blur_sigma" if method == "sag" else "seg_blur_sigma"
            lines.append(f"sigma {p[sigma_key]:g}")
        layer_key = "applied_layers" if column["model"] == "sana" else (
            "seg_applied_layers" if method == "oseg" else f"{method}_applied_layers")
        lines.append("layers " + ", ".join(map(str, p[layer_key])))
    return lines


def centered(draw, text, box, typeface):
    bbox = draw.textbbox((0, 0), text, font=typeface)
    if bbox[2] - bbox[0] > box[2] - box[0] - 12:
        raise ValueError(f"label does not fit: {text}")
    x = (box[0] + box[2] - (bbox[2] - bbox[0])) / 2 - bbox[0]
    y = (box[1] + box[3] - (bbox[3] - bbox[1])) / 2 - bbox[1]
    draw.text((x, y), text, font=typeface, fill="#15202b")


def make_tile(method, columns, selected, scores, output):
    title_font, model_font = font(36, bold=True), font(26, bold=True)
    header_font, id_font, prompt_font = font(20), font(22, bold=True), font(22)
    score_font, small_font = font(20, mono=True), font(16)
    width = PROMPT_WIDTH + 6 * CELL + SCORE_WIDTH
    measure = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    headers = [sum((wrap(measure, text, header_font, CELL - 24)
                    for text in parameter_lines(method, c)), []) for c in columns]
    header_height = 120 + max(map(len, headers)) * 26
    layouts = []
    for prompt in selected:
        lines = wrap(measure, prompt["text"], prompt_font, PROMPT_WIDTH - 40)
        if " ".join(lines) != " ".join(prompt["text"].split()):
            raise ValueError("prompt text lost during wrapping")
        text = "\n".join(lines)
        bbox = measure.multiline_textbbox((0, 0), text, font=prompt_font, spacing=6)
        layouts.append((text, max(CELL, 80 + bbox[3] - bbox[1] + 24)))
    height = header_height + sum(row_height for _, row_height in layouts)
    tile = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(tile)
    draw.rectangle((0, 0, width, header_height), fill="#e8edf3")
    centered(draw, f"{METHODS[method]} / DPG100", (0, 0, width, 58), title_font)
    for k, label in enumerate(("FLUX.2 [klein] 4B", "SANA-1.5 1.6B")):
        x = PROMPT_WIDTH + k * 3 * CELL
        centered(draw, label, (x, 58, x + 3 * CELL, 102), model_font)
    centered(draw, "DPG prompt", (0, 58, PROMPT_WIDTH, 102), model_font)
    score_x = PROMPT_WIDTH + 6 * CELL
    centered(draw, "DPG scores [0,1]", (score_x, 58, width, 102), model_font)
    centered(draw, "FLUX || SANA (image order)", (score_x, 102, width, 140), header_font)
    for col, lines in enumerate(headers):
        x = PROMPT_WIDTH + col * CELL
        for i, line in enumerate(lines):
            centered(draw, line, (x, 106 + i * 26, x + CELL, 132 + i * 26), header_font)
    rows, y = [], header_height
    for i, (prompt, (text, row_height)) in enumerate(zip(selected, layouts)):
        pid = prompt["id"]
        draw.rectangle((0, y, PROMPT_WIDTH, y + row_height), fill="#f5f7f9")
        draw.rectangle((score_x, y, width, y + row_height), fill="#f5f7f9")
        draw.text((20, y + 14), f"{i + 1:02d}. {pid}", font=id_font, fill="#15202b")
        group = "previous prompts" if prompt["group"] == "previous" else "largest current method spread"
        draw.text((20, y + 47), f"{group} / mean {prompt['mean']:.2f} / spread {prompt['spread']:.2f}",
                  font=small_font, fill="#526171")
        draw.multiline_text((20, y + 78), text, font=prompt_font, spacing=6, fill="#27313a")
        images, values = [], []
        for j, column in enumerate(columns):
            x, image_y = PROMPT_WIDTH + j * CELL, y + (row_height - CELL) // 2
            if column["source_run"] is None:
                centered(draw, "нет готового прогона", (x, image_y, x + CELL, image_y + CELL), header_font)
                images.append({"source": None, "reason": "no completed run at the latest fixed parameters",
                               "box": [x, image_y, x + CELL, image_y + CELL]})
                values.append(None)
                continue
            source = Path(column["source_run"]) / "images" / f"{pid}.png"
            data = source.read_bytes()
            with Image.open(io.BytesIO(data)) as image:
                if image.format != "PNG" or image.size != (1024, 1024):
                    raise ValueError(f"invalid source image: {source}")
                image.load()
                reduced = image.convert("RGB").resize((CELL, CELL), Image.Resampling.LANCZOS)
            tile.paste(reduced, (x, image_y))
            images.append({"source": str(source), "sha256": hashlib.sha256(data).hexdigest(),
                           "source_size": [1024, 1024], "box": [x, image_y, x + CELL, image_y + CELL]})
            values.append(scores[column["source_run"]][pid])
        formatted = [f"{v:.2f}" if v is not None else "--" for v in values]
        score_text = " | ".join(formatted[:3]) + " || " + " | ".join(formatted[3:])
        centered(draw, score_text, (score_x, y, width, y + row_height), score_font)
        rows.append({"id": pid, "scores": values, "score_text": score_text,
                     "images": images, "row_box": [0, y, width, y + row_height]})
        draw.line((0, y, width, y), fill="#9aa7b5", width=4 if i == 5 else 1)
        y += row_height
    for x in [0, PROMPT_WIDTH, *(PROMPT_WIDTH + j * CELL for j in range(1, 7)), width - 1]:
        draw.line((x, 58, x, height), fill="#9aa7b5", width=3 if x == PROMPT_WIDTH + 3 * CELL else 1)
    target = output / f"{method}.jpg"
    temporary = target.with_suffix(".jpg.tmp")
    tile.save(temporary, format="JPEG", quality=90, optimize=True, progressive=True)
    os.replace(temporary, target)
    print(f"saved {target.name}: {width}x{height}, {target.stat().st_size / 1e6:.2f} MB", flush=True)
    return {"tile": target.name, "size": [width, height], "columns": columns, "rows": rows,
            "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "flux-root", "sana-root", "followup-root", "pag-root",
                 "output-root", "new-output-root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    raw = args.manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PROMPT_HASH:
        raise ValueError("not the frozen common 100-prompt manifest")
    prompts = json.loads(raw)["prompts"]
    if len(prompts) != 100 or len({p["id"] for p in prompts}) != 100:
        raise ValueError("expected 100 unique prompts")
    if args.output_root.resolve() == args.new_output_root.resolve():
        raise ValueError("the two prompt sets require separate output folders")
    for output in (args.output_root, args.new_output_root):
        if (output / "manifest.json").exists():
            raise FileExistsError(f"completed tiles already exist: {output}")
    runs, scores = load_runs(args, prompts)
    previous, new, ranked = select(prompts, runs, scores)
    parameters = {method: {model: columns[k * 3 + 1] for k, model in enumerate(("flux", "sana"))}
                  for method, columns in runs.items()}
    for output, selected, group in ((args.output_root, previous, "previous_prompts"),
                                    (args.new_output_root, new, "new_disagreement_prompts")):
        output.mkdir(parents=True, exist_ok=True)
        manifest = {"prompt_manifest_sha256": PROMPT_HASH, "prompts": selected, "prompt_set": group,
                    "current_parameters": parameters,
                    "selection": {"mean": "mean of 18 latest-current scores", "spread":
                        "sqrt(mean of the two within-model population variances of nine latest-current method scores)",
                        "rule": "new set: highest spread, no difficulty filter, exclude previous ten IDs",
                        "tie_breaker": "prompt ID", "all_prompts": ranked},
                    "layout": {"cell": CELL, "prompt_width": PROMPT_WIDTH,
                               "score_width": SCORE_WIDTH, "prompt_font_px": 22, "jpeg_quality": 90},
                    "methods": {}}
        for method, columns in runs.items():
            manifest["methods"][method] = make_tile(method, columns, selected, scores, output)
        temporary = output / "manifest.json.tmp"
        temporary.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        os.replace(temporary, output / "manifest.json")
        print(f"completed {group}: {[p['id'] for p in selected]}", flush=True)


if __name__ == "__main__":
    main()

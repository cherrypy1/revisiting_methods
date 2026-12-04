"""One-factor-at-a-time SANA parameter sweep for one guidance method."""

from __future__ import annotations

import argparse
import json
import os
import textwrap
from pathlib import Path

from sana_ofat_prompts import PROMPTS


BASELINE = {
    "cfg": (4.5, {}),
    "cfgpp": (4.5, {"cfgpp_w": 0.7}),
    "cfg0s": (4.5, {"use_zero_init": True, "zero_steps": 2}),
    "apg": (6.0, {"apg_eta": 0.0, "apg_step_radius": 40.0,
                   "apg_momentum": -0.5}),
    "tcfg": (6.0, {"tcfg_rank": 1}),
    "pag": (3.0, {"ptb_scale": 2.0, "applied_layers": [10]}),
    "sag": (4.0, {"ptb_scale": 0.4, "sag_blur_sigma": 3.0,
                   "applied_layers": [10]}),
    "seg": (4.0, {"ptb_scale": 2.0, "seg_blur_sigma": 10.0,
                   "applied_layers": [10]}),
    "oseg": (3.5, {"ptb_scale": 0.7, "seg_blur_sigma": 5.0,
                    "applied_layers": [10]}),
}

# Each axis has one lower and one higher point; all other values stay at BASELINE.
AXES = {
    "cfgpp": (("cfgpp_w", 0.35, 1.05),),
    "cfg0s": (("guidance_scale", 3.0, 6.0), ("zero_steps", 1, 3)),
    "apg": (("guidance_scale", 4.0, 8.0),
            ("apg_step_radius", 20.0, 60.0),
            ("apg_momentum", -0.75, -0.25)),
    "tcfg": (("guidance_scale", 4.0, 8.0),),
    "pag": (("guidance_scale", 2.0, 4.0), ("ptb_scale", 1.0, 3.0)),
    "sag": (("guidance_scale", 2.7, 5.3),
            ("ptb_scale", 0.2, 0.6),
            ("sag_blur_sigma", 1.5, 4.5)),
    "seg": (("guidance_scale", 2.7, 5.3),
            ("ptb_scale", 1.0, 3.0),
            ("seg_blur_sigma", 5.0, 15.0)),
    "oseg": (("guidance_scale", 2.3, 4.7),
             ("ptb_scale", 0.3, 1.1),
             ("seg_blur_sigma", 2.5, 7.5)),
}

ATTENTION_METHODS = {"pag", "sag", "seg", "oseg"}
EXPECTED_ROWS = {"cfg": 7, "cfgpp": 3, "cfg0s": 5, "apg": 7, "tcfg": 3,
                 "pag": 8, "sag": 10, "seg": 10, "oseg": 10}
AXIS_NAMES = {"guidance_scale": "cfg", "cfgpp_w": "w",
              "zero_steps": "zero_steps", "apg_step_radius": "radius",
              "apg_momentum": "momentum", "ptb_scale": "perturb",
              "sag_blur_sigma": "sigma", "seg_blur_sigma": "sigma"}


def rows_for(method):
    scale, params = BASELINE[method]
    baseline = {"id": "current", "changed": None,
                "guidance_scale": scale, "params": dict(params)}
    rows = [baseline]

    if method == "cfg":
        variants = (("cfg_minus_0p5", 4.0), ("cfg_minus_1", 3.5),
                    ("cfg_minus_2", 2.5), ("cfg_plus_0p5", 5.0),
                    ("cfg_plus_1", 5.5), ("cfg_plus_2", 6.5))
        for name, value in variants:
            rows.append({"id": name, "changed": "guidance_scale",
                         "guidance_scale": value, "params": dict(params)})
    else:
        for axis, low, high in AXES[method]:
            for direction, value in (("low", low), ("high", high)):
                candidate = {"id": f"{AXIS_NAMES[axis]}_{direction}", "changed": axis,
                             "guidance_scale": scale, "params": dict(params)}
                if axis == "guidance_scale":
                    candidate["guidance_scale"] = value
                else:
                    candidate["params"][axis] = value
                rows.append(candidate)
        if method in ATTENTION_METHODS:
            for name, layers in (("layer_9", [9]), ("layer_11", [11]),
                                 ("layers_9_10_11", [9, 10, 11])):
                rows.append({"id": name, "changed": "applied_layers",
                             "guidance_scale": scale,
                             "params": {**params, "applied_layers": layers}})

    base = {"guidance_scale": scale, **params}
    signatures = set()
    for index, row in enumerate(rows):
        values = {"guidance_scale": row["guidance_scale"], **row["params"]}
        differing = [key for key in base if values[key] != base[key]]
        if differing != ([] if index == 0 else [row["changed"]]):
            raise ValueError(f"not a one-factor row: {method}/{row['id']}")
        signature = json.dumps(values, sort_keys=True)
        if signature in signatures:
            raise ValueError(f"duplicate SANA settings: {method}/{row['id']}")
        signatures.add(signature)
    if len(rows) != EXPECTED_ROWS[method]:
        raise ValueError(f"wrong SANA row count: {method}")
    return rows


def _font(size):
    from PIL import ImageFont

    for name in ("DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def _valid_image(path, size):
    from PIL import Image

    if not path.is_file():
        return False
    try:
        with Image.open(path) as image:
            if image.size != size:
                return False
            image.verify()
        return True
    except (OSError, ValueError):
        return False


def _save_image(image, path, fmt):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    if fmt == "JPEG":
        image.save(temporary, format=fmt, quality=85, optimize=True)
    else:
        image.save(temporary, format=fmt)
    os.replace(temporary, path)


def _row_label(row):
    p = row["params"]
    lines = [row["id"], f"CFG {row['guidance_scale']:g}"]
    for key, label in (("cfgpp_w", "w"), ("zero_steps", "zero steps"),
                       ("apg_eta", "eta"), ("apg_step_radius", "radius"),
                       ("apg_momentum", "momentum"), ("tcfg_rank", "rank"),
                       ("ptb_scale", "perturb"), ("sag_blur_sigma", "sigma"),
                       ("seg_blur_sigma", "sigma")):
        if key in p:
            lines.append(f"{label} {p[key]:g}")
    if "applied_layers" in p:
        lines.append("layers " + ",".join(str(x) for x in p["applied_layers"]))
    return "\n".join(lines)


def _save_tile(output, method, rows):
    from PIL import Image, ImageDraw

    cell, label, header = 256, 220, 190
    tile = Image.new("RGB", (label + cell * 7, header + cell * len(rows)), "white")
    draw = ImageDraw.Draw(tile)
    draw.text((10, 10), method.upper(), font=_font(26), fill="black")
    for column, prompt in enumerate(PROMPTS[method]):
        x = label + column * cell
        draw.rectangle((x, 0, x + cell, header), fill="#f1f3f5", outline="#adb5bd")
        caption = f"P{column + 1}\n" + "\n".join(textwrap.wrap(prompt, width=29))
        draw.multiline_text((x + 8, 7), caption, font=_font(15), fill="black", spacing=2)
    for index, row in enumerate(rows):
        y = header + index * cell
        draw.rectangle((0, y, label, y + cell), fill="#f1f3f5", outline="#adb5bd")
        draw.multiline_text((9, y + 9), _row_label(row), font=_font(17),
                            fill="black", spacing=3)
        for column in range(7):
            path = output / "preview" / row["id"] / f"p{column + 1}.jpg"
            with Image.open(path) as image:
                tile.paste(image.convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS),
                           (label + column * cell, y))
            draw.rectangle((label + column * cell, y,
                            label + (column + 1) * cell, y + cell), outline="#adb5bd")
    _save_image(tile, output / "tile.jpg", "JPEG")
    print(f"tile -> {output / 'tile.jpg'}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=tuple(BASELINE))
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args(argv)

    model_path = Path(args.model_path).expanduser().resolve()
    if not (model_path / "model_index.json").is_file():
        parser.error(f"SANA checkpoint not found: {model_path}")
    os.environ["SANA_PATH"] = str(model_path)
    method = args.method
    rows = rows_for(method)
    prompts = PROMPTS[method]
    if len(prompts) != 7 or any(len(prompt.split()) < 14 for prompt in prompts):
        raise ValueError(f"SANA prompts need seven entries of at least 14 words: {method}")

    output = Path(args.output_root).expanduser() / method
    manifest = {"method": method, "model_path": str(model_path), "seed": 0,
                "steps": 20, "height": 1024, "width": 1024,
                "preview_height": 512, "preview_width": 512,
                "use_resolution_binning": True, "prompts": prompts, "rows": rows}
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    normalized = json.loads(json.dumps(manifest))
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != normalized:
            raise ValueError(f"existing SANA manifest differs: {manifest_path}")
    else:
        temporary = manifest_path.with_name(manifest_path.name + ".tmp")
        temporary.write_text(json.dumps(manifest, indent=2) + "\n")
        os.replace(temporary, manifest_path)

    from PIL import Image
    from cfgbench.config import method_config_path
    from cfgbench.models.registry import get_model

    config = method_config_path("sana", method)
    if config is None:
        raise FileNotFoundError(f"missing SANA config: {method}")
    handle = get_model("sana").load(config)
    try:
        for row in rows:
            handle.pipe.transformer.p = dict(row["params"])
            for index, prompt in enumerate(prompts, start=1):
                original = output / "images" / row["id"] / f"p{index}.png"
                preview = output / "preview" / row["id"] / f"p{index}.jpg"
                if not _valid_image(original, (1024, 1024)):
                    image = handle.generate(
                        prompt, seed=0, n=1, height=1024, width=1024,
                        num_inference_steps=20, guidance_scale=row["guidance_scale"],
                        use_resolution_binning=True,
                    )[0].convert("RGB")
                    if image.size != (1024, 1024):
                        raise ValueError(f"unexpected SANA image size: {image.size}")
                    _save_image(image, original, "PNG")
                    _save_image(image.resize((512, 512), Image.Resampling.LANCZOS),
                                preview, "JPEG")
                    print(f"{method}/{row['id']}: p{index} -> {original}", flush=True)
                elif not _valid_image(preview, (512, 512)):
                    with Image.open(original) as image:
                        resized = image.convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
                        _save_image(resized, preview, "JPEG")
                    print(f"preview -> {preview}", flush=True)
                else:
                    print(f"skip -> {original}", flush=True)
    finally:
        handle.close()
    _save_tile(output, method, rows)


if __name__ == "__main__":
    main()

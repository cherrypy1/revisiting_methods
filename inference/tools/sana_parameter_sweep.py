"""Compare six parameter settings for each of eight SANA guidance methods."""

from __future__ import annotations

import argparse
import json
import os
import textwrap
from pathlib import Path


PROMPTS = {
    "cfgpp": (
        ("sailboat", "a white sailboat on a calm turquoise lake"),
        ("apples", "two red apples in a blue ceramic bowl"),
        ("bus", "a yellow school bus parked beside a brick building"),
        ("camera", "a silver camera on a wooden desk"),
        ("fox", "a fox sitting in a field of purple flowers"),
    ),
    "cfg0s": (
        ("umbrella", "a green umbrella above a pink armchair"),
        ("pots", "three copper pots hanging on a kitchen wall"),
        ("skateboard", "a blue skateboard leaning against a white fence"),
        ("rabbit", "a rabbit wearing a red scarf in a snowy garden"),
        ("lemonade", "a glass of lemonade beside a sliced lemon"),
    ),
    "apg": (
        ("lantern", "a red lantern on a stone staircase"),
        ("pears", "four pears arranged on a dark table"),
        ("cat", "a black cat beside a yellow suitcase"),
        ("bicycle", "a turquoise bicycle under a flowering cherry tree"),
        ("boat", "a small wooden boat on a foggy river"),
    ),
    "tcfg": (
        ("mailbox", "a blue mailbox in front of an orange door"),
        ("mugs", "two white mugs beside a plate of strawberries"),
        ("horse", "a brown horse standing in a green meadow"),
        ("taxi", "a yellow taxi parked on a rainy street"),
        ("cake", "a pink cake with three candles on a wooden table"),
    ),
    "pag": (
        ("kite", "a red kite flying above a sandy beach"),
        ("notebooks", "three blue notebooks stacked on a desk"),
        ("watering_can", "a green watering can beside a sunflower"),
        ("dog", "a white dog wearing a blue bandana in a park"),
        ("piano", "a black piano next to a tall window"),
    ),
    "sag": (
        ("boots", "a yellow rain boot beside a red rain boot"),
        ("seashells", "three seashells on a pale blue cloth"),
        ("backpack", "a violet backpack leaning against a tree"),
        ("owl", "a white owl perched on a wooden fence"),
        ("tulips", "a glass vase with orange tulips on a table"),
    ),
    "seg": (
        ("train", "a red train crossing a stone bridge"),
        ("fruit", "two oranges and a green apple on a plate"),
        ("chair", "a blue chair beside a yellow lamp"),
        ("penguin", "a penguin wearing a knitted red hat on ice"),
        ("kettle", "a copper kettle on a kitchen stove"),
    ),
    "oseg": (
        ("canoe", "a green canoe on a quiet lake"),
        ("umbrellas", "three colorful umbrellas hanging on a wall"),
        ("teapot", "a yellow teapot next to a blue cup"),
        ("bear", "a brown bear walking through autumn leaves"),
        ("lighthouse", "a red bicycle parked by a white lighthouse"),
    ),
}

# Keep the completed 2026-09-28 sweep reproducible after changing SANA defaults.
CURRENT_20260928 = {
    "cfgpp": (4.5, {"cfgpp_w": 0.6}),
    "cfg0s": (4.5, {"use_zero_init": True, "zero_steps": 1}),
    "apg": (4.5, {"apg_eta": 0.0, "apg_step_radius": 15.0, "apg_momentum": -0.5}),
    "tcfg": (4.5, {"tcfg_rank": 1}),
    "pag": (3.0, {"ptb_scale": 2.0, "applied_layers": [10]}),
    "sag": (4.0, {"ptb_scale": 0.5, "sag_blur_sigma": 2.0, "applied_layers": [10]}),
    "seg": (3.0, {"ptb_scale": 3.0, "seg_blur_sigma": 10.0, "applied_layers": [10]}),
    "oseg": (3.0, {"ptb_scale": 3.0, "seg_blur_sigma": 10.0, "applied_layers": [10]}),
}

# The FLUX row transfers numerical settings, while keeping SANA's attention layer 10.
# Each tuple is (row name, pipeline CFG scale, constructor parameter overrides).
SWEEP = {
    "cfgpp": (
        ("flux", 4.5, {"cfgpp_w": 1.2}),
        ("p1", 4.5, {"cfgpp_w": 0.75}),
        ("p2", 4.5, {"cfgpp_w": 0.9}),
        ("p3", 4.5, {"cfgpp_w": 1.0}),
        ("p4", 4.5, {"cfgpp_w": 1.4}),
    ),
    "cfg0s": (
        ("flux", 7.0, {"zero_steps": 2}),
        ("p1", 3.5, {"zero_steps": 1}),
        ("p2", 4.0, {"zero_steps": 1}),
        ("p3", 5.0, {"zero_steps": 1}),
        ("p4", 6.0, {"zero_steps": 2}),
    ),
    "apg": (
        ("flux", 10.0, {"apg_step_radius": 0.0}),
        ("p1", 4.5, {"apg_step_radius": 0.0}),
        ("p2", 5.5, {"apg_step_radius": 30.0}),
        ("p3", 6.0, {"apg_step_radius": 60.0, "apg_momentum": -0.4}),
        ("p4", 7.0, {"apg_step_radius": 0.0, "apg_momentum": -0.4}),
    ),
    "tcfg": (
        ("flux", 12.0, {}),
        ("p1", 5.5, {}),
        ("p2", 6.5, {}),
        ("p3", 8.0, {}),
        ("p4", 10.0, {}),
    ),
    "pag": (
        ("flux", 4.5, {"ptb_scale": 1.5}),
        ("p1", 2.5, {"ptb_scale": 1.0}),
        ("p2", 3.0, {"ptb_scale": 1.0}),
        ("p3", 4.0, {"ptb_scale": 1.5}),
        ("p4", 5.0, {"ptb_scale": 2.0}),
    ),
    "sag": (
        ("flux", 5.0, {"ptb_scale": 0.4, "sag_blur_sigma": 3.0}),
        ("p1", 3.0, {"ptb_scale": 0.005, "sag_blur_sigma": 1.0}),
        ("p2", 3.0, {"ptb_scale": 0.02, "sag_blur_sigma": 2.0}),
        ("p3", 3.5, {"ptb_scale": 0.05, "sag_blur_sigma": 1.0}),
        ("p4", 4.0, {"ptb_scale": 0.1, "sag_blur_sigma": 2.0}),
    ),
    "seg": (
        ("flux", 4.0, {"ptb_scale": 2.0, "seg_blur_sigma": 10.0}),
        ("p1", 3.0, {"ptb_scale": 1.5, "seg_blur_sigma": 5.0}),
        ("p2", 3.5, {"ptb_scale": 2.0, "seg_blur_sigma": 5.0}),
        ("p3", 3.5, {"ptb_scale": 2.5, "seg_blur_sigma": 10.0}),
        ("p4", 4.0, {"ptb_scale": 1.0, "seg_blur_sigma": 2.0}),
    ),
    "oseg": (
        ("flux", 4.0, {"ptb_scale": 0.75, "seg_blur_sigma": 5.0}),
        ("p1", 3.0, {"ptb_scale": 1.0, "seg_blur_sigma": 5.0}),
        ("p2", 3.0, {"ptb_scale": 1.5, "seg_blur_sigma": 10.0}),
        ("p3", 3.5, {"ptb_scale": 2.0, "seg_blur_sigma": 5.0}),
        ("p4", 4.0, {"ptb_scale": 2.5, "seg_blur_sigma": 10.0}),
    ),
}


def _font(size):
    from PIL import ImageFont

    for name in ("DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def _rows(method):
    from cfgbench.config import method_config_path

    config = method_config_path("sana", method)
    if config is None:
        raise FileNotFoundError(f"missing SANA config: {method}")
    current_scale, current = CURRENT_20260928[method]
    rows = [{"name": "current", "guidance_scale": current_scale,
             "params": dict(current)}]
    for name, guidance_scale, overrides in SWEEP[method]:
        rows.append({"name": name, "guidance_scale": guidance_scale,
                     "params": {**current, **overrides}})
    if len(rows) != 6 or len({(r["guidance_scale"], json.dumps(r["params"], sort_keys=True))
                               for r in rows}) != 6:
        raise ValueError(f"SANA sweep must have six distinct settings: {method}")
    return config, rows


def _label(row):
    names = {"cfgpp_w": "w", "zero_steps": "zero steps", "apg_eta": "eta",
             "apg_step_radius": "radius", "apg_momentum": "momentum",
             "tcfg_rank": "rank", "ptb_scale": "perturb", "sag_blur_sigma": "blur sigma",
             "seg_blur_sigma": "blur sigma"}
    lines = [row["name"], f"CFG {row['guidance_scale']:g}"]
    lines.extend(f"{names.get(k, k)} {v:g}" for k, v in row["params"].items()
                 if k in names)
    return "\n".join(lines)


def _image_ok(path):
    from PIL import Image

    if not path.is_file():
        return False
    try:
        with Image.open(path) as image:
            if image.size != (1024, 1024):
                return False
            image.verify()
        return True
    except (OSError, ValueError):
        return False


def _save_tile(output, method, rows):
    from PIL import Image, ImageDraw

    cell, label, header = 320, 230, 130
    grid = Image.new("RGB", (label + cell * 5, header + cell * 6), "white")
    draw = ImageDraw.Draw(grid)
    prompt_font, row_font = _font(18), _font(19)
    draw.text((12, 10), method.upper(), font=_font(26), fill="black")
    for column, (_, prompt) in enumerate(PROMPTS[method]):
        x = label + column * cell
        draw.rectangle((x, 0, x + cell, header), fill="#f1f3f5", outline="#adb5bd")
        draw.multiline_text((x + 9, 8), "\n".join(textwrap.wrap(prompt, width=29)),
                            font=prompt_font, fill="black", spacing=3)
    for index, row in enumerate(rows):
        y = header + index * cell
        draw.rectangle((0, y, label, y + cell), fill="#f1f3f5", outline="#adb5bd")
        draw.multiline_text((10, y + 10), _label(row), font=row_font, fill="black", spacing=4)
        for column, (prompt_id, _) in enumerate(PROMPTS[method]):
            path = output / "images" / method / row["name"] / f"{prompt_id}.png"
            with Image.open(path) as image:
                grid.paste(image.convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS),
                           (label + column * cell, y))
            draw.rectangle((label + column * cell, y,
                            label + (column + 1) * cell, y + cell), outline="#adb5bd")
    path = output / "tiles" / f"{method}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".png.tmp")
    grid.save(temporary, format="PNG")
    os.replace(temporary, path)
    print(f"tile -> {path}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    model_path = Path(args.model_path).expanduser().resolve()
    if not (model_path / "model_index.json").is_file():
        parser.error(f"SANA checkpoint not found: {model_path}")
    os.environ["SANA_PATH"] = str(model_path)
    output = Path(args.output_dir).expanduser()
    rows_by_method = {method: _rows(method)[1] for method in PROMPTS}
    manifest = {"model_path": str(model_path), "seed": args.seed, "steps": 20,
                "width": 1024, "height": 1024, "prompts": PROMPTS, "rows": rows_by_method}
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != json.loads(json.dumps(manifest)):
            raise ValueError(f"existing sweep manifest differs: {manifest_path}")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    from cfgbench.models.registry import get_model

    for method, rows in rows_by_method.items():
        config, _ = _rows(method)
        handle = get_model("sana").load(config)
        try:
            for row in rows:
                handle.pipe.transformer.p = dict(row["params"])
                for prompt_id, prompt in PROMPTS[method]:
                    path = output / "images" / method / row["name"] / f"{prompt_id}.png"
                    if _image_ok(path):
                        print(f"skip -> {path}", flush=True)
                        continue
                    image = handle.generate(
                        prompt, seed=args.seed, n=1, height=1024, width=1024,
                        num_inference_steps=20, guidance_scale=row["guidance_scale"],
                    )[0].convert("RGB")
                    path.parent.mkdir(parents=True, exist_ok=True)
                    temporary = path.with_suffix(".png.tmp")
                    image.save(temporary, format="PNG")
                    os.replace(temporary, path)
                    print(f"{method}/{row['name']}: {prompt_id} -> {path}", flush=True)
        finally:
            handle.close()
        _save_tile(output, method, rows)


if __name__ == "__main__":
    main()

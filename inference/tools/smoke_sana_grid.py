"""Generate the SANA 10-method, 4-prompt visual smoke grid."""

from __future__ import annotations

import argparse
import os
import textwrap
from pathlib import Path


METHODS = (
    "no_cfg", "cfg", "cfgpp", "cfg0s", "apg", "tcfg", "pag", "sag", "seg", "oseg",
)
PROMPTS = (
    ("bicycle", "a red bicycle leaning against a yellow wall"),
    ("bottles", "three glass bottles on a wooden table"),
    ("teapot", "a blue ceramic teapot beside an orange on a windowsill"),
    ("corgi", "a corgi wearing a purple raincoat in a snowy street"),
)


def _font(size):
    from PIL import ImageFont

    for name in ("DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True, help="local SANA diffusers checkpoint")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    model_path = Path(args.model_path).expanduser().resolve()
    if not (model_path / "model_index.json").is_file():
        parser.error(f"SANA diffusers checkpoint not found: {model_path}")
    os.environ["SANA_PATH"] = str(model_path)

    from PIL import Image, ImageDraw
    from cfgbench.config import method_config_path
    from cfgbench.models.registry import get_model

    output = Path(args.output_dir).expanduser()
    cell, label, header = 320, 120, 110
    grid = Image.new("RGB", (label + cell * len(PROMPTS), header + cell * len(METHODS)), "white")
    draw = ImageDraw.Draw(grid)
    prompt_font = _font(18)
    method_font = _font(22)

    for column, (_, prompt) in enumerate(PROMPTS):
        x = label + column * cell
        draw.rectangle((x, 0, x + cell, header), fill="#f1f3f5", outline="#adb5bd")
        draw.multiline_text(
            (x + 10, 8), "\n".join(textwrap.wrap(prompt, width=30)),
            font=prompt_font, fill="black", spacing=3,
        )

    for row, method in enumerate(METHODS):
        config = method_config_path("sana", method)
        if config is None:
            raise FileNotFoundError(f"missing SANA method config: {method}")
        y = header + row * cell
        draw.rectangle((0, y, label, y + cell), fill="#f1f3f5", outline="#adb5bd")
        draw.text((10, y + cell // 2 - 12), method, font=method_font, fill="black")

        handle = get_model("sana").load(config)
        try:
            for column, (prompt_id, prompt) in enumerate(PROMPTS):
                image = handle.generate(
                    prompt, seed=args.seed, n=1, height=1024, width=1024,
                    num_inference_steps=20,
                )[0].convert("RGB")
                path = output / "images" / method / f"{prompt_id}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                image.save(path)
                image = image.resize((cell, cell), Image.Resampling.LANCZOS)
                x = label + column * cell
                grid.paste(image, (x, y))
                draw.rectangle((x, y, x + cell, y + cell), outline="#adb5bd")
                print(f"{method}: {prompt_id} -> {path}", flush=True)
        finally:
            handle.close()

    output.mkdir(parents=True, exist_ok=True)
    grid_path = output / "grid.png"
    grid.save(grid_path)
    print(f"grid -> {grid_path}", flush=True)


if __name__ == "__main__":
    main()

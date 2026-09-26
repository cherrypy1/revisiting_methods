from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


METHODS = [
    ("apg", "off", "APG"),
    ("apg_joint_c025", "latent", "CONFORM lambda=0.25"),
    ("apg_joint_c050", "latent", "CONFORM lambda=0.50"),
    ("apg_joint_c100", "latent", "CONFORM lambda=1.00"),
]


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    names = [
        f"/usr/share/fonts/dejavu-sans-fonts/{name}",
        f"/usr/share/fonts/truetype/dejavu/{name}",
        name,
    ]
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    raise RuntimeError("DejaVu Sans is required to render readable tiles")


def wrap(draw, text, typeface, width):
    lines = []
    current = ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        if not current or draw.textbbox((0, 0), candidate, font=typeface)[2] <= width:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def find_run(root, method, attend):
    candidates = sorted(
        (path for path in (root / "flux2_klein_base" / "custom" / method / attend).glob("*")
         if (path / "run.json").is_file()),
        key=lambda path: path.name,
    )
    if len(candidates) != 1:
        raise SystemExit(
            f"expected one run for {method}/{attend}, found {len(candidates)}"
        )
    return candidates[0]


def load_runs(root):
    runs = []
    for method, attend, label in METHODS:
        path = find_run(root, method, attend)
        data = json.loads((path / "run.json").read_text())
        runs.append((path, label, data))
    prompts = runs[0][2].get("prompts") or []
    if not prompts or len(prompts) % 5:
        raise SystemExit(f"expected a non-empty multiple of 5 prompts, found {len(prompts)}")
    expected = [(row["id"], row["text"]) for row in prompts]
    for _, _, data in runs[1:]:
        actual = [(row["id"], row["text"]) for row in data.get("prompts") or []]
        if actual != expected:
            raise SystemExit("runs do not contain the same prompt manifest")
    return runs, prompts


def image_path(run, prompt):
    return run / "items" / prompt["category"] / prompt["id"] / "sample_0.png"


def make_tile(runs, prompts, output, start):
    cell = 900
    label_width = 2400
    header_height = 500
    min_row_height = 1200
    label_font = font(105)
    id_font = font(120, bold=True)
    header_font = font(125, bold=True)
    small_font = font(85)
    width = label_width + cell * len(runs)
    selected = prompts[start : start + 5]
    measure = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    layouts = []
    for prompt in selected:
        lines = wrap(measure, prompt["text"], label_font, label_width - 48)
        text = "\n".join(lines)
        bbox = measure.multiline_textbbox(
            (0, 0), text, font=label_font, spacing=15
        )
        kind = (prompt.get("meta") or {}).get("kind", "")
        text_y = 305 if kind else 170
        row_height = max(min_row_height, text_y + bbox[3] - bbox[1] + 48)
        layouts.append((prompt, lines, row_height))
    height = header_height + sum(row_height for _, _, row_height in layouts)
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)

    for column, (_, label, _) in enumerate(runs):
        x = label_width + column * cell
        draw.rectangle((x, 0, x + cell, header_height), fill="#e9edf2", outline="#27313a")
        title = label.replace(" lambda=", "\nlambda\n")
        bbox = draw.multiline_textbbox((0, 0), title, font=header_font, spacing=10, align="center")
        tx = x + (cell - (bbox[2] - bbox[0])) // 2
        ty = (header_height - (bbox[3] - bbox[1])) // 2
        draw.multiline_text((tx, ty), title, fill="#101820", font=header_font, spacing=10, align="center")

    y = header_height
    for prompt, lines, row_height in layouts:
        draw.rectangle((0, y, label_width, y + row_height), fill="#f7f8fa", outline="#27313a")
        draw.text((24, y + 20), prompt["id"], fill="#101820", font=id_font)
        kind = (prompt.get("meta") or {}).get("kind", "")
        text_y = y + 170
        if kind:
            draw.text((24, text_y), kind, fill="#334155", font=label_font)
            text_y += 135
        draw.multiline_text((24, text_y), "\n".join(lines), fill="#101820", font=label_font, spacing=15)

        for column, (run, _, _) in enumerate(runs):
            x = label_width + column * cell
            path = image_path(run, prompt)
            draw.rectangle((x, y, x + cell, y + row_height), outline="#27313a")
            if not path.is_file():
                draw.rectangle((x + 12, y + 12, x + cell - 12, y + row_height - 12), fill="#fff1f1")
                bbox = draw.textbbox((0, 0), "MISSING", font=small_font)
                draw.text((x + (cell - bbox[2]) // 2, y + (row_height - bbox[3]) // 2), "MISSING", fill="#b00020", font=small_font)
                continue
            with Image.open(path) as image:
                image = image.convert("RGB")
                image.thumbnail((cell - 24, cell - 24), Image.Resampling.LANCZOS)
                ox = x + (cell - image.width) // 2
                oy = y + (row_height - image.height) // 2
                canvas.paste(image, (ox, oy))
        y += row_height
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, format="PNG", optimize=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="outputs/conform_manual50")
    parser.add_argument("--out", default="results/conform_manual50/tiles")
    args = parser.parse_args()
    runs, prompts = load_runs(Path(args.root).expanduser())
    out = Path(args.out).expanduser()
    for start in range(0, len(prompts), 5):
        finish = min(start + 4, len(prompts))
        make_tile(runs, prompts, out / f"tile_{start // 5 + 1:02d}_{prompts[start]['id']}-{prompts[finish]['id']}.png", start)
    print(f"created {len(prompts) // 5} tiles in {out}")


if __name__ == "__main__":
    main()

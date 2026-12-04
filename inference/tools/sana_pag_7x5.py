"""Compare seven SANA PAG settings on five frozen DPG prompts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shlex
import subprocess
import textwrap
from pathlib import Path

from sana_dpg100 import _save_image, _valid_image, _write_json


CASES = {
    "A": (3.0, 0.25, [10]),
    "B": (3.0, 0.5, [10]),
    "C": (3.0, 0.5, [8]),
    "D": (3.0, 1.0, [8]),
    "E": (3.0, 0.5, [4]),
    "F": (3.0, 0.5, [0]),
    "G": (4.5, 0.5, [8]),
}
SELECTION_SEED = 42
IMAGE_SIZE = (1024, 1024)
PREVIEW_SIZE = (512, 512)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select(source_path):
    source_path = Path(source_path)
    source = json.loads(source_path.read_text())
    rows = source["prompts"]
    if (source.get("benchmark") != "dpg" or len(rows) != 100
            or len({row["id"] for row in rows}) != 100):
        raise ValueError("expected the frozen 100-prompt DPG manifest")
    return {"benchmark": "dpg", "selection_seed": SELECTION_SEED,
            "source_manifest_sha256": _sha256(source_path),
            "prompts": random.Random(SELECTION_SEED).sample(rows, 5)}


def _read_selection(manifest_path, source_path):
    selected = json.loads(Path(manifest_path).read_text())
    if selected != select(source_path):
        raise ValueError("five-prompt manifest differs from the frozen DPG source")
    return selected


def settings_for(case):
    cfg, scale, layers = CASES[case]
    return {"guidance_scale": cfg,
            "params": {"ptb_scale": scale, "applied_layers": layers}}


def run(case, manifest_path, source_path, model_path, output_root):
    from PIL import Image
    from cfgbench.config import method_config_path
    from cfgbench.models.registry import get_model

    manifest_path = Path(manifest_path)
    manifest = _read_selection(manifest_path, source_path)
    model_path = Path(model_path).expanduser().resolve()
    if not (model_path / "model_index.json").is_file():
        raise FileNotFoundError(f"SANA checkpoint not found: {model_path}")
    os.environ["SANA_PATH"] = str(model_path)
    output = Path(output_root) / case
    settings = settings_for(case)
    config = {"case": case, "model_path": str(model_path),
              "prompt_manifest_sha256": _sha256(manifest_path),
              "prompt_ids": [row["id"] for row in manifest["prompts"]],
              "seed": 0, "steps": 20, "height": 1024, "width": 1024,
              "use_resolution_binning": True, "settings": settings}
    config_path = output / "run.json"
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise ValueError(f"existing PAG run differs: {config_path}")
    else:
        _write_json(config_path, config)

    missing = [row for row in manifest["prompts"]
               if not _valid_image(output / "images" / f"{row['id']}.png", IMAGE_SIZE)]
    if missing:
        (output / "complete.json").unlink(missing_ok=True)
        method_config = method_config_path("sana", "pag")
        if method_config is None:
            raise FileNotFoundError("missing SANA PAG config")
        handle = get_model("sana").load(method_config)
        try:
            handle.pipe.transformer.p = dict(settings["params"])
            for index, row in enumerate(missing, 1):
                image = handle.generate(
                    row["text"], seed=0, n=1, height=1024, width=1024,
                    num_inference_steps=20,
                    guidance_scale=settings["guidance_scale"],
                    use_resolution_binning=True,
                )[0].convert("RGB")
                if image.size != IMAGE_SIZE:
                    raise ValueError(f"unexpected SANA image size: {image.size}")
                (output / "preview" / f"{row['id']}.jpg").unlink(missing_ok=True)
                _save_image(image, output / "images" / f"{row['id']}.png", "PNG")
                print(f"{case}: generated {index}/{len(missing)} {row['id']}", flush=True)
        finally:
            handle.close()

    for row in manifest["prompts"]:
        source = output / "images" / f"{row['id']}.png"
        if not _valid_image(source, IMAGE_SIZE):
            raise RuntimeError(f"generation incomplete: {source}")
        preview = output / "preview" / f"{row['id']}.jpg"
        if not _valid_image(preview, PREVIEW_SIZE):
            with Image.open(source) as image:
                small = image.convert("RGB").resize(PREVIEW_SIZE, Image.Resampling.LANCZOS)
                _save_image(small, preview, "JPEG")
    _write_json(output / "complete.json", config)
    print(f"{case}: 5 PNG and JPEG previews verified", flush=True)


def submit(manifest_path, source_path, model_path, output_root, dry_run=False):
    manifest_path = Path(manifest_path).expanduser().resolve()
    source_path = Path(source_path).expanduser().resolve()
    _read_selection(manifest_path, source_path)
    model_path = Path(model_path).expanduser().resolve()
    if not (model_path / "model_index.json").is_file():
        raise FileNotFoundError(f"SANA checkpoint not found: {model_path}")
    output_root = Path(output_root).expanduser().resolve()
    jobs_path = output_root / "jobs.json"
    digest = _sha256(manifest_path)
    index = (json.loads(jobs_path.read_text()) if jobs_path.is_file()
             else {"prompt_manifest_sha256": digest, "jobs": []})
    if index["prompt_manifest_sha256"] != digest:
        raise ValueError("existing jobs use a different prompt manifest")
    recorded = {row["case"] for row in index["jobs"]}
    if len(recorded) != len(index["jobs"]):
        raise ValueError("duplicate PAG job in index")
    script = Path(__file__).with_suffix(".sbatch")
    for case in CASES:
        if case in recorded:
            print(f"already submitted: {case}", flush=True)
            continue
        name = f"sana-pag-{case}"
        export = (f"ALL,SANA_PATH={model_path},SANA_PAG_MANIFEST={manifest_path},"
                  f"SANA_PAG_SOURCE={source_path},SANA_PAG_OUTPUT={output_root}")
        command = ["sbatch", "--parsable", f"--job-name={name}",
                   f"--output={output_root / 'logs' / (name + '-%j.out')}",
                   f"--export={export}", str(script), case]
        if dry_run:
            print(shlex.join(command), flush=True)
            continue
        (output_root / "logs").mkdir(parents=True, exist_ok=True)
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        job_id = result.stdout.strip().split(";", 1)[0]
        if not job_id.isdigit():
            raise RuntimeError(f"unrecognized sbatch output: {result.stdout!r}")
        index["jobs"].append({"case": case, "job_id": job_id,
                              "settings": settings_for(case)})
        _write_json(jobs_path, index)
        print(f"submitted {case}: {job_id}", flush=True)


def status(manifest_path, source_path, output_root):
    manifest = _read_selection(manifest_path, source_path)
    root = Path(output_root)
    complete = 0
    for case in CASES:
        output = root / case
        ids = [row["id"] for row in manifest["prompts"]]
        images = sum(_valid_image(output / "images" / f"{pid}.png", IMAGE_SIZE)
                     for pid in ids)
        previews = sum(_valid_image(output / "preview" / f"{pid}.jpg", PREVIEW_SIZE)
                       for pid in ids)
        done = images == previews == 5 and (output / "complete.json").is_file()
        complete += done
        print(f"{case}: png={images}/5 jpeg={previews}/5 complete={done}")
    print(f"total: {complete}/7 complete")


def _font(size):
    from PIL import ImageFont

    for name in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                 "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"):
        if Path(name).is_file():
            return ImageFont.truetype(name, size)
    return ImageFont.load_default()


def assemble(manifest_path, source_path, output_root):
    from PIL import Image, ImageDraw

    manifest = _read_selection(manifest_path, source_path)
    root = Path(output_root)
    cell, label_width, header_height = 256, 400, 104
    tile = Image.new("RGB", (label_width + 7 * cell, header_height + 5 * cell),
                     (248, 248, 248))
    draw = ImageDraw.Draw(tile)
    header_font, id_font, text_font = _font(19), _font(18), _font(15)
    draw.rectangle((0, 0, tile.width, header_height), fill=(232, 237, 243))
    draw.rectangle((0, header_height, label_width, tile.height), fill=(242, 245, 249))
    draw.text((18, 38), "DPG prompt / PAG configuration", font=header_font,
              fill=(25, 33, 42))
    for col, (case, (cfg, scale, layers)) in enumerate(CASES.items()):
        x = label_width + col * cell
        for line, label in enumerate((case, f"CFG {cfg:g}, scale {scale:g}",
                                      f"layers {','.join(map(str, layers))}")):
            bbox = draw.textbbox((0, 0), label, font=header_font)
            draw.text((x + (cell - (bbox[2] - bbox[0])) / 2, 10 + line * 27),
                      label, font=header_font, fill=(25, 33, 42))
        for row_index, prompt in enumerate(manifest["prompts"]):
            y = header_height + row_index * cell
            path = root / case / "preview" / f"{prompt['id']}.jpg"
            if not _valid_image(path, PREVIEW_SIZE):
                raise RuntimeError(f"missing or invalid preview: {path}")
            with Image.open(path) as image:
                tile.paste(image.convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS),
                           (x, y))
    for row_index, prompt in enumerate(manifest["prompts"]):
        y = header_height + row_index * cell
        draw.text((18, y + 15), f"{row_index + 1}. {prompt['id']}",
                  font=id_font, fill=(25, 33, 42))
        lines = textwrap.wrap(prompt["text"], width=43)
        if len(lines) > 11:
            lines = lines[:11]
            lines[-1] = lines[-1].rstrip(" .") + "..."
        for line_index, line in enumerate(lines):
            draw.text((18, y + 47 + line_index * 18), line,
                      font=text_font, fill=(64, 72, 82))
    for col in range(8):
        x = label_width + col * cell
        draw.line((x, 0, x, tile.height), fill=(210, 216, 224), width=2)
    for row_index in range(6):
        y = header_height + row_index * cell
        draw.line((0, y, tile.width, y), fill=(210, 216, 224), width=2)
    target = root / "tile.jpg"
    temporary = root / "tile.jpg.tmp"
    tile.save(temporary, format="JPEG", quality=88, optimize=True, progressive=True)
    os.replace(temporary, target)
    print(f"saved {target} ({tile.width}x{tile.height})")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    choose = sub.add_parser("select")
    choose.add_argument("--source", required=True)
    choose.add_argument("--manifest", required=True)
    for name in ("run", "submit", "status", "assemble"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--manifest", required=True)
        cmd.add_argument("--source", required=True)
        cmd.add_argument("--output-root", required=True)
        if name in ("run", "submit"):
            cmd.add_argument("--model-path", required=True)
        if name == "run":
            cmd.add_argument("--case", required=True, choices=tuple(CASES))
        if name == "submit":
            cmd.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "select":
        _write_json(Path(args.manifest), select(args.source))
        print(f"selected 5 DPG prompts -> {args.manifest}")
    elif args.command == "run":
        run(args.case, args.manifest, args.source, args.model_path, args.output_root)
    elif args.command == "submit":
        submit(args.manifest, args.source, args.model_path, args.output_root, args.dry_run)
    elif args.command == "status":
        status(args.manifest, args.source, args.output_root)
    else:
        assemble(args.manifest, args.source, args.output_root)


if __name__ == "__main__":
    main()

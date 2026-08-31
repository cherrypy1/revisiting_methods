from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import os
import sys
from ast import literal_eval
from pathlib import Path
from typing import Any


def find_project_root() -> Path:
    candidates = []
    if os.environ.get("ARXIV_GRID_ROOT"):
        candidates.append(Path(os.environ["ARXIV_GRID_ROOT"]).expanduser())
    candidates.append(Path.cwd())
    candidates.extend(Path(__file__).resolve().parents)

    for root in candidates:
        if (
            (root / "configs" / "flux2").is_dir()
            and (root / "pipelines" / "Flux-2-4b-klein").is_dir()
        ):
            return root

    return Path.cwd()


REPO_ROOT = find_project_root()
DEFAULT_CONFIG_DIR = REPO_ROOT / "configs" / "flux2"
DEFAULT_PIPELINE_DIR = REPO_ROOT / "pipelines" / "Flux-2-4b-klein"
DEFAULT_OUT_ROOT = REPO_ROOT / "arxiv_gen"
DEFAULT_MODEL_ID = "black-forest-labs/FLUX.2-klein-base-4B"

METHOD_ALIASES = {
    "apg": "apg",
    "cfg": "cfg",
    "cfg++": "cfgpp",
    "cfgpp": "cfgpp",
    "cfg-zero": "cfg0s",
    "cfg-zero*": "cfg0s",
    "cfg0s": "cfg0s",
    "no-cfg": "no_cfg",
    "no_cfg": "no_cfg",
    "oseg": "oseg",
    "pag": "pag",
    "sag": "sag",
    "seg": "seg_sigma10",
    "seg_sigma10": "seg_sigma10",
    "seg_sigmainf": "seg_sigmainf",
    "tcfg": "tcfg",
}

PIPELINE_FILES = {
    "apg": "apg",
    "cfg": "cfg",
    "cfg0s": "cfg0s",
    "cfgpp": "cfgpp",
    "no_cfg": "cfg",
    "oseg": "oseg",
    "pag": "pag",
    "sag": "sag",
    "seg_sigma10": "seg",
    "seg_sigmainf": "seg",
    "tcfg": "tcfg",
}

PIPELINE_CLASSES = {
    "apg": "Flux2KleinAPGPipeline",
    "cfg": "Flux2KleinPipeline",
    "cfg0s": "Flux2KleinCFG0SPipeline",
    "cfgpp": "Flux2KleinCFGPPPipeline",
    "no_cfg": "Flux2KleinPipeline",
    "oseg": "Flux2KleinOSEGPipeline",
    "pag": "Flux2KleinPAGPipeline",
    "sag": "Flux2KleinSAGPipeline",
    "seg_sigma10": "Flux2KleinSegPipeline",
    "seg_sigmainf": "Flux2KleinSegPipeline",
    "tcfg": "Flux2KleinTCFGPipeline",
}

RUNTIME_KEYS = {"batch_size", "n_samples", "seed", "method"}


def read_prompts(path: str | Path) -> list[str]:
    path = Path(path)
    prompts = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            prompts.append(line)
    return prompts


def parse_config_value(value: str) -> Any:
    value = value.strip()
    if value == "":
        return {}
    lowered = value.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered in {"none", "null"}:
        return None
    try:
        return literal_eval(value)
    except (ValueError, SyntaxError):
        pass
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value.strip("'\"")


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    try:
        import yaml

        return yaml.safe_load(path.read_text()) or {}
    except ImportError:
        pass

    config: dict[str, Any] = {}
    section = None
    for raw_line in path.read_text().splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if not line.startswith(" "):
            key, value = line.split(":", 1)
            key = key.strip()
            value = value.strip()
            if value:
                config[key] = parse_config_value(value)
                section = None
            else:
                config[key] = {}
                section = config[key]
            continue
        if section is not None:
            key, value = line.strip().split(":", 1)
            section[key.strip()] = parse_config_value(value)
    return config


def normalize_method_name(method: str) -> str:
    key = method.strip().lower().replace(" ", "_")
    return METHOD_ALIASES.get(key, key)


def resolve_flux_config(method: str, config_dir: str | Path = DEFAULT_CONFIG_DIR) -> Path:
    config_dir = Path(config_dir)
    name = normalize_method_name(method)
    path = config_dir / f"{name}.yaml"
    if path.is_file():
        return path

    matches = sorted(config_dir.glob(f"{name}*.yaml"))
    if len(matches) == 1:
        return matches[0]
    if matches:
        options = ", ".join(p.stem for p in matches)
        raise ValueError(f"Ambiguous method {method!r}: {options}")
    raise FileNotFoundError(path)


def generation_params_from_config(path: str | Path) -> dict[str, Any]:
    config = load_yaml_config(path)
    params = dict(config.get("generation_params", {}) or {})
    if "steps" in params and "num_inference_steps" not in params:
        params["num_inference_steps"] = params.pop("steps")
    if "scale" in params and "guidance_scale" not in params:
        params["guidance_scale"] = params.pop("scale")
    for key in RUNTIME_KEYS:
        params.pop(key, None)
    return params


def load_source_class(module_name: str, path: Path, class_name: str):
    if not path.is_file():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return getattr(module, class_name)


def load_method_pipeline(
    base: Any,
    method: str,
    *,
    pipeline_dir: str | Path = DEFAULT_PIPELINE_DIR,
) -> Any:
    method_name = normalize_method_name(method)
    file_stem = PIPELINE_FILES.get(method_name, method_name)
    class_name = PIPELINE_CLASSES.get(method_name)
    if class_name is None:
        raise ValueError(f"Unknown Flux2 method: {method}")

    path = Path(pipeline_dir) / f"{file_stem}.py"
    pipeline_class = load_source_class(f"_arxiv_flux2_{file_stem}", path, class_name)
    if not hasattr(pipeline_class, "from_pipe"):
        raise TypeError(f"{class_name} from {path} has no from_pipe()")
    return pipeline_class.from_pipe(base)


def execution_device(pipe: Any) -> Any:
    import torch

    device = getattr(pipe, "_execution_device", None)
    if device is None:
        device = getattr(pipe, "device", None)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return device


def make_generator(pipe: Any, seed: int):
    import torch

    return torch.Generator(device=execution_device(pipe)).manual_seed(int(seed))


def call_pipeline(pipe: Any, prompt: str, params: dict[str, Any], seed: int):
    kwargs = dict(params)
    kwargs["generator"] = make_generator(pipe, seed)
    kwargs["num_images_per_prompt"] = 1

    signature = inspect.signature(pipe.__call__).parameters
    if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in signature.values()):
        kwargs = {key: value for key, value in kwargs.items() if key in signature}
    result = pipe(prompt=prompt, **kwargs)
    return result.images[0]


def short_name(text: str, limit: int = 42) -> str:
    keep = []
    for ch in text.lower():
        if ch.isalnum():
            keep.append(ch)
        elif keep and keep[-1] != "_":
            keep.append("_")
    name = "".join(keep).strip("_")
    return name[:limit].strip("_") or "prompt"


def fit_square(image: Any, size: int) -> Any:
    from PIL import Image

    image = image.convert("RGB")
    image.thumbnail((size, size), Image.Resampling.LANCZOS)
    tile = Image.new("RGB", (size, size), "white")
    x = (size - image.width) // 2
    y = (size - image.height) // 2
    tile.paste(image, (x, y))
    return tile


def load_font(size: int, bold: bool = False):
    from PIL import ImageFont

    names = [
        "/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf" if bold else "/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
    ]
    for name in names:
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def wrap_text(draw: Any, text: str, font: Any, width: int) -> list[str]:
    lines = []
    line = ""
    for word in text.split():
        candidate = f"{line} {word}".strip()
        box = draw.textbbox((0, 0), candidate, font=font)
        if not line or box[2] - box[0] <= width:
            line = candidate
        else:
            lines.append(line)
            line = word
    if line:
        lines.append(line)
    return lines or [text]


def draw_prompt_grid(
    images: list[Any],
    prompts: list[str],
    title: str,
    subtitle: str,
    out_path: str | Path,
    tile_size: int = 320,
) -> Path:
    from PIL import Image, ImageDraw

    cols = 5
    rows = 5
    gap = 8
    margin = 18
    label_h = 58
    header_h = 74
    width = margin * 2 + cols * tile_size + (cols - 1) * gap
    height = margin * 2 + header_h + rows * (tile_size + label_h) + (rows - 1) * gap

    grid = Image.new("RGB", (width, height), "#f8fafc")
    draw = ImageDraw.Draw(grid)
    title_font = load_font(24, bold=True)
    subtitle_font = load_font(14)
    label_font = load_font(12)

    draw.text((margin, margin), title, fill="#0f172a", font=title_font)
    draw.text((margin, margin + 34), subtitle, fill="#475569", font=subtitle_font)

    for i in range(rows * cols):
        row = i // cols
        col = i % cols
        x = margin + col * (tile_size + gap)
        y = margin + header_h + row * (tile_size + label_h + gap)

        if i < len(images):
            grid.paste(fit_square(images[i], tile_size), (x, y))
            draw.rectangle([x, y, x + tile_size - 1, y + tile_size - 1], outline="#cbd5e1")
            label = f"{i + 1}. {prompts[i]}"
        else:
            draw.rectangle([x, y, x + tile_size - 1, y + tile_size - 1], fill="#e2e8f0", outline="#cbd5e1")
            label = ""

        label_y = y + tile_size + 6
        for line in wrap_text(draw, label, label_font, tile_size - 8)[:3]:
            draw.text((x + 4, label_y), line, fill="#334155", font=label_font)
            label_y += 16

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out_path, "JPEG", quality=94, optimize=True, progressive=True)
    return out_path


def chunks(items: list[str], size: int):
    for start in range(0, len(items), size):
        yield start, items[start:start + size]


def generate_flux_prompt_grids(
    base: Any,
    prompts: list[str],
    method: str,
    *,
    out_root: str | Path = DEFAULT_OUT_ROOT,
    config_dir: str | Path = DEFAULT_CONFIG_DIR,
    pipeline_dir: str | Path = DEFAULT_PIPELINE_DIR,
    start: int = 0,
    limit: int | None = None,
    seed: int = 7,
    samples_per_prompt: int = 1,
    tile_size: int = 320,
) -> list[Path]:
    prompts = list(prompts)
    if start:
        prompts = prompts[start:]
    if limit is not None:
        prompts = prompts[:limit]
    if not prompts:
        raise ValueError("No prompts to generate.")
    if samples_per_prompt < 1:
        raise ValueError("samples_per_prompt must be >= 1.")

    config_path = resolve_flux_config(method, config_dir)
    method_name = config_path.stem
    params = generation_params_from_config(config_path)
    pipe = load_method_pipeline(base, method_name, pipeline_dir=pipeline_dir)

    out_dir = Path(out_root) / method_name
    out_dir.mkdir(parents=True, exist_ok=True)

    saved = []
    for batch_no, (batch_start, batch_prompts) in enumerate(chunks(prompts, 25), start=1):
        batch_dir = out_dir / f"batch_{batch_no:03d}"
        image_dir = batch_dir / "images"
        image_dir.mkdir(parents=True, exist_ok=True)

        (batch_dir / "prompts.txt").write_text("\n".join(batch_prompts) + "\n")
        meta = {
            "method": method_name,
            "config": str(config_path),
            "pipeline_dir": str(pipeline_dir),
            "seed": seed,
            "samples_per_prompt": samples_per_prompt,
            "generation_params": params,
            "prompt_offset": start + batch_start,
        }
        (batch_dir / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))

        for sample_idx in range(samples_per_prompt):
            images = []
            current_seed = seed + sample_idx
            for prompt_idx, prompt in enumerate(batch_prompts, start=1):
                image = call_pipeline(pipe, prompt, params, current_seed)
                images.append(image)
                global_idx = start + batch_start + prompt_idx
                name = f"p{global_idx:03d}_s{sample_idx:02d}_{short_name(prompt)}.jpg"
                image.save(image_dir / name, "JPEG", quality=94, optimize=True, progressive=True)
                print(f"saved image: {image_dir / name}")

            title = f"Flux2 Klein Base / {method_name}"
            subtitle = (
                f"prompts {start + batch_start + 1}-{start + batch_start + len(batch_prompts)}; "
                f"seed={current_seed}; config={config_path.name}"
            )
            grid_path = batch_dir / f"grid_s{sample_idx:02d}.jpg"
            saved.append(draw_prompt_grid(images, batch_prompts, title, subtitle, grid_path, tile_size))
            print(f"saved grid: {grid_path}")

    return saved


def load_base_model(model_id: str = DEFAULT_MODEL_ID, device_map: str = "cuda"):
    import torch
    from diffusers import Flux2KleinPipeline

    return Flux2KleinPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map=device_map,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Flux2 5x5 prompt grids for arxiv figures.")
    parser.add_argument("method", help="Flux method config name, e.g. cfg, cfgpp, apg, sag, seg_sigma10.")
    parser.add_argument("prompts_file", help="Text file with one prompt per line.")
    parser.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    parser.add_argument("--config-dir", default=str(DEFAULT_CONFIG_DIR))
    parser.add_argument("--pipeline-dir", default=str(DEFAULT_PIPELINE_DIR))
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--samples-per-prompt", type=int, default=1)
    parser.add_argument("--tile-size", type=int, default=320)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--device-map", default="cuda")
    args = parser.parse_args()

    base = load_base_model(args.model_id, args.device_map)
    generate_flux_prompt_grids(
        base,
        read_prompts(args.prompts_file),
        args.method,
        out_root=args.out_root,
        config_dir=args.config_dir,
        pipeline_dir=args.pipeline_dir,
        start=args.start,
        limit=args.limit,
        seed=args.seed,
        samples_per_prompt=args.samples_per_prompt,
        tile_size=args.tile_size,
    )


if __name__ == "__main__":
    main()

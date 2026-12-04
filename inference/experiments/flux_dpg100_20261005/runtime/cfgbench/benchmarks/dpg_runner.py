import importlib.util
import os
from pathlib import Path


MODEL_NAME = "mplug_visual-question-answering_coco_large_en"


def find_model():
    requested = os.environ.get("DPG_MPLUG_MODEL") or os.environ.get("MPLUG_VQA_MODEL")
    if requested:
        path = Path(requested).expanduser().resolve()
        if path.is_dir():
            return path
        raise FileNotFoundError(f"DPG_MPLUG_MODEL does not exist: {path}")

    cache = Path.home() / ".cache" / "modelscope"
    candidates = [
        Path.home() / "models" / MODEL_NAME,
        cache / "damo" / MODEL_NAME,
        cache / "hub" / "damo" / MODEL_NAME,
        cache / "hub" / "models" / "damo" / MODEL_NAME,
    ]
    for path in candidates:
        if path.is_dir():
            return path.resolve()

    raise FileNotFoundError(
        "local DPG mPLUG model not found; download it on the login node with: "
        "modelscope download --model damo/mplug_visual-question-answering_coco_large_en "
        "--local_dir ~/models/mplug_visual-question-answering_coco_large_en; then export "
        "DPG_MPLUG_MODEL=~/models/mplug_visual-question-answering_coco_large_en"
    )


def main():
    root = Path(os.environ.get("DPG_ROOT", Path.home() / "ELLA")).expanduser()
    source = root / "dpg_bench" / "compute_dpg_bench.py"
    spec = importlib.util.spec_from_file_location("ella_compute_dpg_bench", source)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"cannot load DPG scorer: {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    model = find_model()
    base = module.MPLUG

    class LocalMPLUG(base):
        def __init__(self, ckpt=None, device="gpu"):
            super().__init__(ckpt=str(model), device=device)

    module.MPLUG = LocalMPLUG
    module.main()


if __name__ == "__main__":
    main()

import importlib
import importlib.metadata
import json
import sys
from pathlib import Path


MODEL_ID = "black-forest-labs/FLUX.2-klein-base-4B"
DIFFUSERS_COMMIT = "3467efa65a27e4b4c3caa6e01ebb9ca035e14674"
ROOT = Path(__file__).resolve().parent.parent


def main():
    sys.path.insert(0, str(ROOT))
    failed = []

    def check(name, action):
        try:
            value = action()
            suffix = f" {value}" if value else ""
            print(f"[OK]   {name}{suffix}")
        except Exception as error:
            failed.append(name)
            print(f"[FAIL] {name}: {error}")

    modules = [
        "torch",
        "numpy",
        "PIL",
        "diffusers",
        "transformers",
        "accelerate",
        "safetensors",
        "huggingface_hub",
        "spacy",
    ]
    for name in modules:
        check(name, lambda name=name: getattr(importlib.import_module(name), "__version__", ""))

    def diffusers_commit():
        direct = importlib.metadata.distribution("diffusers").read_text("direct_url.json")
        commit = json.loads(direct or "{}").get("vcs_info", {}).get("commit_id")
        if commit != DIFFUSERS_COMMIT:
            raise RuntimeError(f"expected {DIFFUSERS_COMMIT}, found {commit}")
        return commit

    check("pinned Diffusers commit", diffusers_commit)

    def flux_imports():
        from diffusers.loaders import Flux2LoraLoaderMixin
        from diffusers.models import AutoencoderKLFlux2, Flux2Transformer2DModel
        from diffusers.models.attention_dispatch import dispatch_attention_fn
        from diffusers.models.transformers.transformer_flux2 import (
            Flux2AttnProcessor,
            Flux2ParallelSelfAttnProcessor,
            _get_qkv_projections,
        )
        from transformers import Qwen2TokenizerFast, Qwen3ForCausalLM

        values = (
            Flux2LoraLoaderMixin,
            AutoencoderKLFlux2,
            Flux2Transformer2DModel,
            dispatch_attention_fn,
            Flux2AttnProcessor,
            Flux2ParallelSelfAttnProcessor,
            _get_qkv_projections,
            Qwen2TokenizerFast,
            Qwen3ForCausalLM,
        )
        return f"({len(values)} symbols)"

    check("FLUX.2 and attention APIs", flux_imports)

    def spacy_model():
        import spacy

        nlp = spacy.load("en_core_web_sm")
        doc = nlp("a cat beside a wooden table")
        if not any(token.pos_ == "NOUN" for token in doc):
            raise RuntimeError("English model produced no nouns")
        return nlp.meta.get("version", "")

    check("spaCy en_core_web_sm", spacy_model)

    def model_cache():
        from huggingface_hub import snapshot_download

        path = snapshot_download(MODEL_ID, local_files_only=True)
        return path

    check("local FLUX.2 snapshot", model_cache)

    def tokenizer_offsets():
        from transformers import Qwen2TokenizerFast

        from pipelines.flux2_klein_base.attend import Subject, prompt_tokens

        tokenizer = Qwen2TokenizerFast.from_pretrained(
            MODEL_ID,
            subfolder="tokenizer",
            local_files_only=True,
        )
        tokens = prompt_tokens(tokenizer, "a cat on a table", [Subject("cat", 2, 5)])
        if not tokens.token_positions or not tokens.groups[0]:
            raise RuntimeError("prompt token offsets are empty")
        return f"({len(tokens.token_positions)} prompt tokens)"

    check("Qwen chat template and offsets", tokenizer_offsets)

    def attend_math():
        import torch

        from pipelines.flux2_klein_base.attend import attention_loss

        attention = torch.softmax(torch.randn(1, 4, 2), dim=-1)
        loss, scores, dominant = attention_loss(attention, [[0], [1]], 2, 2)
        if not torch.isfinite(loss) or scores.shape != (1, 2) or len(dominant) != 2:
            raise RuntimeError("invalid A&E loss output")
        return "CPU autograd primitives ready"

    check("A&E smoothing and loss", attend_math)
    check(
        "composable pipeline import",
        lambda: importlib.import_module("pipelines.flux2_klein_base.pipeline").__name__,
    )

    if failed:
        print("\nA&E preflight failed: " + ", ".join(failed))
        return 1
    print("\nA&E preflight passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

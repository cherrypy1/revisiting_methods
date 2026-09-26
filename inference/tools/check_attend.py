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

    def conform_groups():
        import spacy

        from pipelines.flux2_klein_base.conform import extract_semantic_groups

        groups = extract_semantic_groups(
            "a green dog and a white clock",
            nlp=spacy.load("en_core_web_sm"),
        )
        values = [[member.text for member in group.members] for group in groups]
        if values != [["green", "dog"], ["white", "clock"]]:
            raise RuntimeError(f"unexpected semantic groups: {values}")
        return values

    check("CONFORM semantic groups", conform_groups)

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

    def manual_manifest_offsets(relative, expected):
        from cfgbench.runs import _custom_prompts
        from pipelines.flux2_klein_base.attend import prompt_tokens
        from pipelines.flux2_klein_base.conform import (
            manual_semantic_groups,
            map_semantic_tokens,
        )
        from transformers import Qwen2TokenizerFast

        tokenizer = Qwen2TokenizerFast.from_pretrained(
            MODEL_ID,
            subfolder="tokenizer",
            local_files_only=True,
        )
        prompts = _custom_prompts(ROOT / relative)
        if len(prompts) != expected:
            raise RuntimeError(f"expected {expected} prompts, found {len(prompts)}")
        mapped = 0
        for prompt in prompts:
            groups = manual_semantic_groups(
                prompt.text, prompt.meta["token_groups"]
            )
            tokens = prompt_tokens(
                tokenizer,
                prompt.text,
                [group.root for group in groups],
            )
            semantic = map_semantic_tokens(tokens, groups)
            if not semantic.groups:
                raise RuntimeError(f"no groups resolved for {prompt.id}")
            mapped += sum(len(member) for group in semantic.groups for member in group)
        return f"({len(prompts)} prompts, {mapped} mapped subtoken positions)"

    check(
        "manual CONFORM 50 groups and Qwen offsets",
        lambda: manual_manifest_offsets(
            "experiments/conform_manual50/prompts.json", 50
        ),
    )
    check(
        "manual DPG 40 groups and Qwen offsets",
        lambda: manual_manifest_offsets(
            "experiments/conform_dpg_manual40/prompts.json", 40
        ),
    )

    def attend_math():
        import torch

        from pipelines.flux2_klein_base.attend import attention_loss

        attention = torch.softmax(torch.randn(1, 4, 2), dim=-1)
        loss, scores, dominant = attention_loss(attention, [[0], [1]], 2, 2)
        if not torch.isfinite(loss) or scores.shape != (1, 2) or len(dominant) != 2:
            raise RuntimeError("invalid A&E loss output")
        return "CPU autograd primitives ready"

    check("A&E smoothing and loss", attend_math)

    def conform_math():
        import torch

        from pipelines.flux2_klein_base.conform import info_nce, project_conflict

        embeddings = torch.tensor(
            [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]],
            requires_grad=True,
        )
        loss, negatives, pairs = info_nce(
            embeddings, torch.tensor([0, 0, 1, 1]), temperature=0.5
        )
        loss.backward()
        projected = project_conflict(
            torch.tensor([1.0, 0.0]), torch.tensor([-1.0, 1.0])
        )
        if negatives != 2 or pairs != 4 or embeddings.grad is None:
            raise RuntimeError("invalid CONFORM loss output")
        if float((projected * torch.tensor([1.0, 0.0])).sum()) < -1e-6:
            raise RuntimeError("invalid PCGrad projection")
        return "InfoNCE and PCGrad primitives ready"

    check("CONFORM math", conform_math)
    check(
        "composable pipeline import",
        lambda: importlib.import_module("pipelines.flux2_klein_base.pipeline").__name__,
    )

    if failed:
        print("\nA&E/CONFORM preflight failed: " + ", ".join(failed))
        return 1
    print("\nA&E/CONFORM preflight passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""TIIF-Bench adapter — instruction-following benchmark (arXiv:2506.02161).

Used by Z-Image and Qwen-Image alongside GenEval/DPG/OneIG, and it covers dimensions the
other three cannot measure: negation, comparison, differentiation, numeracy, 3D spatial.

Layout (repo cloned to $TIIF_ROOT, default ~/TIIF-Bench):
    data/testmini_prompts/<dim>_prompts.jsonl        277 prompts, 39 dimensions
    data/testmini_eval_prompts/<dim>_eval_prompts.jsonl   matching yes/no questions
Prompt record: {"type", "short_description", "long_description"}
Eval record   : {"type", "yn_question_list", "yn_answer_list"}   (paired by line index)

We use the SHORT prompt variant: measured on the real T5 tokenizer it averages 26.6
tokens (p90 = 52, only 2% exceed 77), safe for every text encoder in the study; the long
variant averages 134. Override with TIIF_VARIANT=long.

SCORING. The official metric asks a VLM the per-prompt yes/no questions and scores the
fraction answered correctly. The upstream script (eval/eval_with_vlm.py) only speaks to an
OpenAI-compatible endpoint (gpt-4o by default), which we cannot use on this cluster, so the
judge is reimplemented here with a LOCAL Qwen2.5-VL — the same model OneIG's alignment
scorer already runs. Set $TIIF_JUDGE to a local weights dir (see scripts/fetch_hf_curl.py).

If the judge weights are missing, evaluate() raises rather than returning a placeholder:
a non-empty metrics block marks an item eval-done, so a fake score would be permanently
baked in and silently skipped on resume.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from .base import BenchmarkAdapter, PromptSpec
from ._util import env_path

TIIF_ROOT = env_path("TIIF_ROOT", Path.home() / "TIIF-Bench")
JUDGE_PATH = os.environ.get(
    "TIIF_JUDGE", "/scratch/ws/aaturevich-cfgbench/models/qwen25vl7b")

_YES = re.compile(r"\byes\b", re.I)
_NO = re.compile(r"\bno\b", re.I)


class TIIFAdapter(BenchmarkAdapter):
    name = "tiif"
    eval_needs_gpu = True          # local VLM judge
    default_samples_per_prompt = 1

    # ---- prompts -----------------------------------------------------------
    def prompts(self) -> list[PromptSpec]:
        split = os.environ.get("TIIF_SPLIT", "testmini")
        variant = os.environ.get("TIIF_VARIANT", "short")
        key = f"{variant}_description"
        pdir = TIIF_ROOT / "data" / f"{split}_prompts"
        edir = TIIF_ROOT / "data" / f"{split}_eval_prompts"
        if not pdir.is_dir():
            raise FileNotFoundError(
                f"TIIF prompts not found at {pdir}. Clone "
                f"https://github.com/A113N-W3I/TIIF-Bench or set $TIIF_ROOT.")

        out: list[PromptSpec] = []
        for f in sorted(pdir.glob("*_prompts.jsonl")):
            dim = f.name.replace("_prompts.jsonl", "")
            ef = edir / f"{dim}_eval_prompts.jsonl"
            evals = []
            if ef.exists():
                evals = [json.loads(l) for l in ef.read_text().splitlines() if l.strip()]
            for i, line in enumerate(f.read_text().splitlines()):
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                text = rec.get(key) or rec.get("short_description") or ""
                if not text:
                    continue
                ev = evals[i] if i < len(evals) else {}
                meta = dict(rec)
                meta["yn_question_list"] = ev.get("yn_question_list", [])
                meta["yn_answer_list"] = ev.get("yn_answer_list", [])
                out.append(PromptSpec(id=f"{dim}_{i:04d}", text=text,
                                      category=rec.get("type", dim), meta=meta))
        return out

    # ---- judge -------------------------------------------------------------
    def _load_judge(self):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        if not Path(JUDGE_PATH).exists():
            raise FileNotFoundError(
                f"TIIF judge weights not found at {JUDGE_PATH}. Fetch them with\n"
                f"  python scripts/fetch_hf_curl.py Qwen/Qwen2.5-VL-7B-Instruct {JUDGE_PATH}\n"
                f"(the huggingface_hub client stalls on this cluster; curl works), "
                f"or point $TIIF_JUDGE at an existing copy.")
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            JUDGE_PATH, torch_dtype=torch.float16, device_map="cuda")
        model.eval()
        return model, AutoProcessor.from_pretrained(JUDGE_PATH)

    @staticmethod
    def _ask(model, proc, image, question: str) -> str:
        import torch
        msgs = [{"role": "user", "content": [
            {"type": "image"},
            {"type": "text",
             "text": f"{question.strip()} Answer with exactly one word: yes or no."}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = proc(text=[text], images=[image], return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=5, do_sample=False)
        trimmed = gen[0][inputs["input_ids"].shape[1]:]
        return proc.decode(trimmed, skip_special_tokens=True)

    def evaluate(self, items, workdir) -> dict[str, dict]:
        from PIL import Image

        model, proc = self._load_judge()
        metrics: dict[str, dict] = {}
        try:
            for it in items:
                qs = it.prompt.meta.get("yn_question_list") or []
                ans = it.prompt.meta.get("yn_answer_list") or []
                if not qs:
                    continue
                img = Image.open(it.image_path).convert("RGB")
                correct = 0
                for q, expected in zip(qs, ans):
                    reply = self._ask(model, proc, img, q)
                    said_yes = bool(_YES.search(reply)) and not _NO.search(reply)
                    want_yes = str(expected).strip().lower().startswith("y")
                    correct += int(said_yes == want_yes)
                metrics[it.item_id] = {
                    "score": correct / len(qs),          # fraction of questions right
                    "all_correct": float(correct == len(qs)),
                    "n_questions": float(len(qs)),
                }
        finally:
            del model
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass
        return metrics

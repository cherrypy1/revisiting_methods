"""TIIF-Bench short/long prompts with a local Qwen2.5-VL-7B judge.

The official evaluation uses GPT-4o or Qwen2.5-VL-72B. This local 7B judge is
an alternate protocol; its scores must not be compared to the official leaderboard.
Set TIIF_ROOT to the TIIF-Bench checkout and TIIF_JUDGE to local judge weights.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from statistics import mean

from ._util import env_path
from .base import BenchmarkAdapter, PromptSpec


_ANSWER = re.compile(r"\s*(yes|no)[.!]?\s*", re.I)
_GROUPS = {
    "Attribute": ("shape+color", "color+texture", "texture+color", "shape+texture"),
    "Relation": ("2d_spatial_relation", "3d_spatial_relation", "action+2d", "action+3d"),
    "Reasoning": ("numeracy", "negation", "differentiation", "comparison"),
    "Attribute+Relation": ("action+color", "action+texture", "color+2d", "color+3d",
                           "shape+2d", "shape+3d", "texture+2d", "texture+3d"),
    "Attribute+Reasoning": ("numeracy+color", "numeracy+texture", "comparison+color",
                            "comparison+texture", "differentiation+color",
                            "differentiation+texture", "negation+color", "negation+texture"),
    "Relation+Reasoning": ("numeracy+2d", "numeracy+3d", "comparison+2d",
                           "comparison+3d", "differentiation+2d", "differentiation+3d",
                           "negation+2d", "negation+3d"),
    "Text Generation": ("text",),
    "Style Control": ("style",),
    "Complex": ("real_world",),
}


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line_no, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            raise ValueError(f"empty TIIF record at {path}:{line_no}")
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid TIIF JSON at {path}:{line_no}") from exc
        if not isinstance(rec, dict):
            raise ValueError(f"TIIF record must be an object at {path}:{line_no}")
        rows.append(rec)
    if not rows:
        raise ValueError(f"TIIF file is empty: {path}")
    return rows


def _questions(questions, answers, where: str):
    if (not isinstance(questions, list) or not isinstance(answers, list)
            or not questions or len(questions) != len(answers)):
        raise ValueError(f"TIIF questions/answers are missing or mismatched: {where}")
    if any(not isinstance(q, str) or not q.strip() for q in questions):
        raise ValueError(f"TIIF question is empty: {where}")
    if any(not isinstance(a, str) or a.strip().lower() not in ("yes", "no")
           for a in answers):
        raise ValueError(f"TIIF answer is not yes/no: {where}")
    return questions, [a.strip().lower() for a in answers]


class TIIFAdapter(BenchmarkAdapter):
    name = "tiif"
    eval_needs_gpu = True
    default_samples_per_prompt = 1

    def prompts(self) -> list[PromptSpec]:
        split = os.environ.get("TIIF_SPLIT", "testmini")
        variant = os.environ.get("TIIF_VARIANT", "short")
        if variant not in ("short", "long"):
            raise ValueError("TIIF_VARIANT must be short or long")
        root = env_path("TIIF_ROOT", Path.home() / "TIIF-Bench")
        pdir = root / "data" / f"{split}_prompts"
        edir = root / "data" / f"{split}_eval_prompts"
        if not pdir.is_dir() or not edir.is_dir():
            raise FileNotFoundError(f"TIIF prompt/evaluation directories not found: {pdir}, {edir}")

        pfiles = {p.name[:-len("_prompts.jsonl")]: p for p in pdir.glob("*_prompts.jsonl")}
        efiles = {p.name[:-len("_eval_prompts.jsonl")]: p
                  for p in edir.glob("*_eval_prompts.jsonl")}
        if not pfiles or pfiles.keys() != efiles.keys():
            raise ValueError(f"TIIF prompt/evaluation files differ: {sorted(pfiles)}, {sorted(efiles)}")

        out = []
        for dim, path in sorted(pfiles.items()):
            prompt_rows = _read_jsonl(path)
            eval_rows = _read_jsonl(efiles[dim])
            if len(prompt_rows) != len(eval_rows):
                raise ValueError(f"TIIF record counts differ for {dim}: "
                                 f"{len(prompt_rows)} prompts, {len(eval_rows)} evaluations")
            for i, (rec, ev) in enumerate(zip(prompt_rows, eval_rows)):
                where = f"{dim}:{i}"
                if rec.get("type") != dim or ev.get("type") != dim:
                    raise ValueError(f"TIIF dimension mismatch: {where}")
                prompt = rec.get(f"{variant}_description")
                if not isinstance(prompt, str) or not prompt.strip():
                    raise ValueError(f"TIIF {variant} prompt is empty: {where}")
                questions, answers = _questions(ev.get("yn_question_list"),
                                                ev.get("yn_answer_list"), where)
                meta = dict(rec)
                meta["yn_question_list"] = questions
                meta["yn_answer_list"] = answers
                out.append(PromptSpec(id=f"{dim}_{i:04d}", text=prompt,
                                      category=dim, meta=meta))
        return out

    def _load_judge(self):
        weights = os.environ.get("TIIF_JUDGE")
        if not weights or not Path(weights).expanduser().is_dir():
            raise FileNotFoundError("Set TIIF_JUDGE to local Qwen2.5-VL-7B-Instruct weights")
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        weights = str(Path(weights).expanduser())
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            weights, torch_dtype=torch.float16, device_map="cuda")
        model.eval()
        return model, AutoProcessor.from_pretrained(weights)

    @staticmethod
    def _ask(model, proc, image, question: str) -> str:
        import torch

        messages = [{"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": f"{question.strip()} Answer with exactly one word: yes or no."},
        ]}]
        text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = proc(text=[text], images=[image], return_tensors="pt").to(model.device)
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=5, do_sample=False)
        tokens = output[0][inputs["input_ids"].shape[1]:]
        return proc.decode(tokens, skip_special_tokens=True)

    def evaluate(self, items, workdir) -> dict[str, dict]:
        from PIL import Image

        model, proc = self._load_judge()
        metrics = {}
        try:
            for item in items:
                questions, answers = _questions(item.prompt.meta.get("yn_question_list"),
                                                item.prompt.meta.get("yn_answer_list"), item.item_id)
                with Image.open(item.image_path) as image:
                    image = image.convert("RGB")
                    correct = 0
                    for question, expected in zip(questions, answers):
                        reply = self._ask(model, proc, image, question)
                        match = _ANSWER.fullmatch(reply)
                        if match is None:
                            raise ValueError(f"TIIF judge returned an invalid yes/no answer for "
                                             f"{item.item_id}: {reply!r}")
                        correct += int(match.group(1).lower() == expected)
                metrics[item.item_id] = {
                    "score": correct / len(questions),
                    "correct": correct,
                    "n_questions": len(questions),
                    "all_correct": int(correct == len(questions)),
                }
        finally:
            del model
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass
        return metrics

    def summarize(self, metrics: dict[str, dict], prompts) -> dict:
        categories = {p.id: p.category for p in prompts}
        counts: dict[str, list[int]] = {}
        for item_id, metric in metrics.items():
            prompt_id = item_id.split("/")[-2]
            dim = categories[prompt_id]
            slot = counts.setdefault(dim, [0, 0, 0])
            slot[0] += int(metric["correct"])
            slot[1] += int(metric["n_questions"])
            slot[2] += 1
        by_category = {
            dim: {"score": correct / questions, "correct": correct,
                  "n_questions": questions, "n": n}
            for dim, (correct, questions, n) in counts.items()
        }
        by_group = {
            name: mean(by_category[dim]["score"] for dim in dims if dim in by_category)
            for name, dims in _GROUPS.items() if any(dim in by_category for dim in dims)
        }
        total_correct = sum(row[0] for row in counts.values())
        total_questions = sum(row[1] for row in counts.values())
        overall = {
            "score": mean(v["score"] for v in by_category.values()) if by_category else 0.0,
            "nine_group_score": mean(by_group.values()) if by_group else 0.0,
            "micro_score": total_correct / total_questions if total_questions else 0.0,
            "correct": total_correct,
            "n_questions": total_questions,
            "n_categories": len(by_category),
            "n": len(metrics),
        }
        return {
            "by_category": by_category, "by_group": by_group,
            "overall": overall, "n": len(metrics),
            "judge_protocol": "local Qwen2.5-VL-7B-Instruct (alternate to official TIIF evaluation)",
            "variant": os.environ.get("TIIF_VARIANT", "short"),
            "split": os.environ.get("TIIF_SPLIT", "testmini"),
        }

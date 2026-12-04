from __future__ import annotations

from pathlib import Path

from .base import BenchmarkAdapter


class CustomAdapter(BenchmarkAdapter):
    name = "custom"
    eval_needs_gpu = False

    def prompts(self):
        return []

    def evaluate(self, items, workdir: Path):
        raise RuntimeError("custom prompt runs do not have a benchmark evaluator")

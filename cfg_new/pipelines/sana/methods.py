"""SANA method factory: builds SanaPipeline and wraps the transformer with the
guidance wrapper selected by `method`. Weights live on /scratch (home quota)."""

import os

import torch
from diffusers import SanaPipeline

from .pipeline_sana_methods import _GuidanceWrapper

SANA_PATH = os.environ.get("SANA_PATH", "/scratch/ws/aaturevich-cfgbench/models/sana15_1.6b")


def build(device, method: str, **params):
    # fp32: measured on V100 fp32 = 9.0 s/img vs bf16 13.7 (bf16 is emulated on sm70),
    # and fp16 gives NaN at guidance >= 4.5.
    pipe = SanaPipeline.from_pretrained(SANA_PATH, torch_dtype=torch.float32).to(device)
    pipe.transformer = _GuidanceWrapper(pipe.transformer, pipe, method, **params)
    return pipe

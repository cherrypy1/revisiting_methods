"""SANA method factory: builds SanaPipeline with the selected guidance wrapper."""

import os

import torch
from diffusers import SanaPipeline

from .pipeline_sana_methods import _GuidanceWrapper

def build(device, method: str, pretrained=None, **params):
    # fp32: measured on V100 fp32 = 9.0 s/img vs bf16 13.7 (bf16 is emulated on sm70),
    # and fp16 gives NaN at guidance >= 4.5.
    path = pretrained or os.environ.get("SANA_PATH")
    if not path:
        raise ValueError("set SANA_PATH to the local SANA 1.5 checkpoint directory")
    pipe = SanaPipeline.from_pretrained(path, torch_dtype=torch.float32).to(device)
    if method == "cfgpp":
        config = pipe.scheduler.config
        if (config.algorithm_type != "dpmsolver++" or config.solver_order != 2
                or config.solver_type != "midpoint"
                or config.prediction_type != "flow_prediction"):
            raise ValueError("SANA CFG++ requires flow DPM-Solver++ 2M midpoint")
    pipe.transformer = _GuidanceWrapper(pipe.transformer, pipe, method, **params)
    if method == "cfgpp":
        original_step = pipe.scheduler.step

        def cfgpp_step(*args, **kwargs):
            offset = pipe.transformer._cfgpp_offset
            if offset is None:
                if not pipe.do_classifier_free_guidance:
                    return original_step(*args, **kwargs)
                raise RuntimeError("CFG++ scheduler step has no guided denoising term")
            result = original_step(*args, **kwargs)
            pipe.transformer._cfgpp_offset = None
            if isinstance(result, tuple):
                return (result[0] + offset.to(result[0].dtype), *result[1:])
            result.prev_sample = result.prev_sample + offset.to(result.prev_sample.dtype)
            return result

        pipe.scheduler.step = cfgpp_step
    return pipe

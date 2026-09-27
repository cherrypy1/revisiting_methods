"""SANA 1.5 with the classical CFG-family guidance methods.

Design: instead of copying SanaPipeline.__call__ (≈200 lines of setup we would then have
to keep in sync with upstream), we wrap the transformer. The pipeline always computes

    out = uncond + gs * (text - uncond)

so if a method wants some other prediction F(uncond, text), the wrapper returns the pair
(uncond, uncond + (F - uncond)/gs), which the pipeline's own formula collapses back to
exactly F. Methods needing an extra forward (PAG/SEG/OSEG/SAG) run it inside the wrapper.

SANA specifics that matter here:
  * self-attention is LINEAR (SanaLinearAttnProcessor2_0, ReLU feature map, no softmax
    N x N matrix), cross-attention is standard. So the perturbation methods are adapted:
      - PAG   : identity self-attention  -> output = value (skip token mixing)
      - SEG   : gaussian-blur the query spatially before the linear-attention kernel
      - OSEG  : blur only the query component orthogonal to its per-token key
      - SAG   : needs a saliency map. Linear attention has no explicit attention matrix,
                but SANA's latent is small (32x compression -> 32x32 = 1024 tokens at
                1024px), so we materialise the implicit weights relu(q)·relu(k)^T once,
                cheaply, and use their row-mean as saliency.
  * CFG++ modifies the sampler step, not just the prediction, so the wrapper solves for
    the velocity that makes FlowMatchEuler land on the CFG++ update.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..sd35.pipeline_stable_diffusion_3_methods import (
    _gaussian_blur_2d, apg_combine, cfg0s_combine, tcfg_combine,
)


def _spatial(x_bdn: torch.Tensor):
    """(B, heads, dim, N) -> (B, heads*dim, H, W) if N is a perfect square."""
    b, h, d, n = x_bdn.shape
    side = math.isqrt(n)
    if side * side != n:
        return None, None
    return x_bdn.reshape(b, h * d, side, side), side


class SanaPerturbAttnProcessor:
    """Linear-attention processor that perturbs ONLY the last batch chunk.

    mode: "identity" (PAG) | "blur" (SEG) | "blur_orth" (OSEG)
    """

    def __init__(self, mode: str, blur_sigma: float = 10.0, chunks: int = 3):
        self.mode = mode
        self.blur_sigma = blur_sigma
        self.chunks = chunks

    def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                 attention_mask=None, **kwargs):
        original_dtype = hidden_states.dtype
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states

        query = attn.to_q(hidden_states)
        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)
        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        query = query.transpose(1, 2).unflatten(1, (attn.heads, -1))          # B,h,d,N
        key = key.transpose(1, 2).unflatten(1, (attn.heads, -1)).transpose(2, 3)  # B,h,N,d
        value = value.transpose(1, 2).unflatten(1, (attn.heads, -1))          # B,h,d,N

        n_chunk = max(1, hidden_states.shape[0] // self.chunks)

        if self.mode == "identity":
            # PAG: replace token mixing with identity -> the block just passes values.
            out = value.clone()
            out[-n_chunk:] = value[-n_chunk:]
            hs = out.flatten(1, 2).transpose(1, 2).to(original_dtype)
            hs = attn.to_out[0](hs)
            hs = attn.to_out[1](hs)
            if original_dtype == torch.float16:
                hs = hs.clip(-65504, 65504)
            return hs

        q_ptb = query[-n_chunk:]
        img, side = _spatial(q_ptb)
        if img is not None:
            if self.mode == "blur_orth":
                k_ptb = key[-n_chunk:].transpose(2, 3)                        # B,h,d,N
                k_norm = F.normalize(k_ptb.float(), dim=2)
                par = (q_ptb.float() * k_norm).sum(dim=2, keepdim=True) * k_norm
                target = (q_ptb.float() - par).to(q_ptb.dtype)
                img, side = _spatial(target)
            ks = max(3, math.ceil(6 * self.blur_sigma) + 1)
            blurred = _gaussian_blur_2d(img.float(), ks, self.blur_sigma)
            blurred = blurred.reshape(q_ptb.shape).to(q_ptb.dtype)
            if self.mode == "blur_orth":
                k_ptb = key[-n_chunk:].transpose(2, 3)
                k_norm = F.normalize(k_ptb.float(), dim=2)
                par = (q_ptb.float() * k_norm).sum(dim=2, keepdim=True) * k_norm
                blurred = (par + blurred.float()).to(q_ptb.dtype)
            query = torch.cat([query[:-n_chunk], blurred], dim=0)

        query = F.relu(query)
        key = F.relu(key)
        query, key, value = query.float(), key.float(), value.float()
        value = F.pad(value, (0, 0, 0, 1), mode="constant", value=1.0)
        scores = torch.matmul(value, key)
        hs = torch.matmul(scores, query)
        hs = hs[:, :, :-1] / (hs[:, :, -1:] + 1e-15)
        hs = hs.flatten(1, 2).transpose(1, 2).to(original_dtype)
        hs = attn.to_out[0](hs)
        hs = attn.to_out[1](hs)
        if original_dtype == torch.float16:
            hs = hs.clip(-65504, 65504)
        return hs


class SanaSAGAttnProcessor:
    """SAG for linear attention: materialise the implicit weights to get a saliency map,
    then blur the perturb chunk's values where attention concentrates."""

    def __init__(self, blur_sigma: float = 2.0, chunks: int = 3):
        self.blur_sigma = blur_sigma
        self.chunks = chunks

    def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                 attention_mask=None, **kwargs):
        original_dtype = hidden_states.dtype
        self_attn = encoder_hidden_states is None
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states

        query = attn.to_q(hidden_states)
        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)
        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        query = query.transpose(1, 2).unflatten(1, (attn.heads, -1))
        key = key.transpose(1, 2).unflatten(1, (attn.heads, -1)).transpose(2, 3)
        value = value.transpose(1, 2).unflatten(1, (attn.heads, -1))
        n_chunk = max(1, hidden_states.shape[0] // self.chunks)

        if self_attn:
            qr = F.relu(query[-n_chunk:]).float()      # B,h,d,N
            kr = F.relu(key[-n_chunk:]).float()        # B,h,N,d
            w = torch.matmul(kr, qr)                   # B,h,N,N  (N ~ 1024, cheap here)
            w = w / (w.sum(dim=-2, keepdim=True) + 1e-15)
            sal = w.mean(dim=1).mean(dim=-1)           # B,N
            n = sal.shape[-1]
            side = math.isqrt(n)
            if side * side == n:
                s = sal.reshape(-1, 1, side, side)
                lo = s.amin(dim=(-2, -1), keepdim=True)
                hi = s.amax(dim=(-2, -1), keepdim=True)
                mask = ((s - lo) / (hi - lo).clamp(min=1e-6))
                v = value[-n_chunk:].float()
                vi, _ = _spatial(v)
                ks = max(3, 2 * int(2 * self.blur_sigma) + 1)
                vb = _gaussian_blur_2d(vi, ks, self.blur_sigma)
                vi_new = vi * (1 - mask) + vb * mask
                value = torch.cat([value[:-n_chunk],
                                   vi_new.reshape(v.shape).to(value.dtype)], dim=0)

        query = F.relu(query)
        key = F.relu(key)
        query, key, value = query.float(), key.float(), value.float()
        value = F.pad(value, (0, 0, 0, 1), mode="constant", value=1.0)
        scores = torch.matmul(value, key)
        hs = torch.matmul(scores, query)
        hs = hs[:, :, :-1] / (hs[:, :, -1:] + 1e-15)
        hs = hs.flatten(1, 2).transpose(1, 2).to(original_dtype)
        hs = attn.to_out[0](hs)
        hs = attn.to_out[1](hs)
        if original_dtype == torch.float16:
            hs = hs.clip(-65504, 65504)
        return hs


class _GuidanceWrapper(nn.Module):
    """Wraps the transformer so the pipeline's own CFG formula reproduces our method.

    The pipeline computes ``uncond + gs*(text - uncond)``. We return
    ``(uncond, uncond + (F - uncond)/gs)`` so that expression collapses to F exactly.
    """

    def __init__(self, transformer, pipe, method: str, **params):
        super().__init__()
        self.t = transformer
        self.pipe = pipe
        self.method = method
        self.p = params
        self._step = 0
        self._prev_delta = None

    # the pipeline reads these off the transformer
    @property
    def config(self):
        return self.t.config

    @property
    def dtype(self):
        return self.t.dtype

    def _perturbed(self, hidden_states, kwargs, n):
        """Run one extra forward on the conditional latent with perturbed self-attn."""
        m = self.method
        procs = self.t.attn_processors
        orig = dict(procs)
        if m == "pag":
            rep = SanaPerturbAttnProcessor("identity", chunks=1)
        elif m == "sag":
            rep = SanaSAGAttnProcessor(blur_sigma=self.p.get("sag_blur_sigma", 2.0), chunks=1)
        elif m == "oseg":
            rep = SanaPerturbAttnProcessor("blur_orth",
                                           self.p.get("seg_blur_sigma", 10.0), chunks=1)
        else:  # seg
            rep = SanaPerturbAttnProcessor("blur",
                                           self.p.get("seg_blur_sigma", 10.0), chunks=1)
        layers = self.p.get("applied_layers")
        new = {}
        for k, v in procs.items():
            hit = True
            if layers:
                try:
                    blk = int(k.split(".")[1])
                    hit = blk in layers
                except (IndexError, ValueError):
                    hit = False
            # perturb only the image self-attention (attn1); attn2 is cross-attention
            new[k] = rep if (hit and ".attn1." in k) else v
        self.t.set_attn_processor(new)
        try:
            cond = hidden_states[n:]           # conditional half only
            kw = dict(kwargs)
            for key in ("encoder_hidden_states", "encoder_attention_mask", "timestep"):
                if key in kw and torch.is_tensor(kw[key]) and kw[key].shape[0] == 2 * n:
                    kw[key] = kw[key][n:]
            out = self.t(cond, **kw)[0].float()
        finally:
            self.t.set_attn_processor(orig)
        return out

    @property
    def gs(self) -> float:
        # taken from the live pipeline so it always matches what the caller passed
        return float(getattr(self.pipe, "guidance_scale", 1.0) or 1.0)

    def forward(self, hidden_states, **kwargs):
        out = self.t(hidden_states, **kwargs)[0].float()
        m = self.method
        if hidden_states.shape[0] % 2 != 0 or m == "no_cfg":
            return (out,)

        n = hidden_states.shape[0] // 2
        uncond, text = out[:n], out[n:]

        if m == "cfg":
            f = uncond + self.gs * (text - uncond)
        elif m == "cfg0s":
            f = cfg0s_combine(text, uncond, self.gs, self._step,
                              self.p.get("zero_steps", 0), self.p.get("use_zero_init", True))
        elif m == "apg":
            f, self._prev_delta = apg_combine(
                text, uncond, self.gs, self.p.get("apg_eta", 0.0),
                self.p.get("apg_step_radius", 15.0), self.p.get("apg_momentum", -0.5),
                self._prev_delta)
        elif m == "tcfg":
            f = tcfg_combine(text, uncond, self.gs, self.p.get("tcfg_rank", 1))
        elif m == "cfgpp":
            # CFG++ renoises with the UNCONDITIONAL eps; express the required velocity so
            # FlowMatchEuler's x + (s_next - s)*v lands on that update.
            w = self.p.get("cfgpp_w", self.gs)
            sig = self.pipe.scheduler.sigmas
            i = min(self._step, len(sig) - 1)
            s = sig[i].to(out.device, torch.float32)
            s_n = sig[i + 1].to(out.device, torch.float32) if i + 1 < len(sig) else s * 0
            x = hidden_states[:n].float()
            x0_u, x0_t = x - s * uncond, x - s * text
            x0_g = x0_u + w * (x0_t - x0_u)
            eps_u = x0_u + uncond
            x_next = (1.0 - s_n) * x0_g + s_n * eps_u
            denom = (s_n - s)
            f = (x_next - x) / (denom if abs(float(denom)) > 1e-8 else 1e-8)
        elif m in ("pag", "seg", "oseg", "sag"):
            ptb = self._perturbed(hidden_states, kwargs, n)
            scale = self.p.get("ptb_scale", 3.0)
            f = text + (self.gs - 1.0) * (text - uncond) + scale * (text - ptb)
        else:
            raise ValueError(f"unknown method: {m!r}")

        self._step += 1
        # invert the pipeline's CFG so it reconstructs f
        text_eff = uncond + (f - uncond) / self.gs
        return (torch.cat([uncond, text_eff], dim=0).to(out.dtype),)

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
                cheaply, and use their spatial attention as saliency.
    SEG and OSEG query blurring are adaptations to SANA's ReLU linear attention; the
    softmax-attention equivalence and OSEG orthogonality proof do not transfer directly.
  * CFG++ modifies the sampler step, not just the prediction. The scheduler integrates
    unconditional predictions, then adds the guided denoising term after its step.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .helpers import (
    _gaussian_blur_2d, apg_combine, cfg0s_combine, tcfg_combine,
)


def _spatial(x_bdn: torch.Tensor, shape):
    """(B, heads, dim, N) -> (B, heads*dim, H, W)."""
    b, h, d, n = x_bdn.shape
    height, width = shape
    if height * width != n:
        raise ValueError(f"attention tokens {n} do not match latent grid {shape}")
    return x_bdn.reshape(b, h * d, height, width)


class SanaPerturbAttnProcessor:
    """Linear-attention processor that perturbs ONLY the last batch chunk.

    mode: "identity" (PAG) | "blur" (SEG) | "blur_orth" (OSEG)
    """

    def __init__(self, mode: str, blur_sigma: float = 10.0, chunks: int = 3,
                 spatial_shape=None):
        self.mode = mode
        self.blur_sigma = blur_sigma
        self.chunks = chunks
        self.spatial_shape = spatial_shape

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
        img = _spatial(q_ptb, self.spatial_shape)
        if self.mode == "blur_orth":
            k_ptb = key[-n_chunk:].transpose(2, 3)                        # B,h,d,N
            k_norm = F.normalize(k_ptb.float(), dim=2)
            par = (q_ptb.float() * k_norm).sum(dim=2, keepdim=True) * k_norm
            target = (q_ptb.float() - par).to(q_ptb.dtype)
            img = _spatial(target, self.spatial_shape)
        ks = max(3, math.ceil(6 * self.blur_sigma) + 1)
        blurred = _gaussian_blur_2d(img.float(), ks, self.blur_sigma)
        blurred = blurred.reshape(q_ptb.shape).to(q_ptb.dtype)
        if self.mode == "blur_orth":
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
    """Record the implicit self-attention map used to degrade the latent for SAG."""

    def __init__(self, spatial_shape):
        self.spatial_shape = spatial_shape
        self.maps = []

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
        if self_attn:
            n = hidden_states.shape[0] // 2
            qr = F.relu(query[:n]).float()             # B,h,d,N
            kr = F.relu(key[:n]).float()               # B,h,N,d
            w = torch.matmul(kr, qr)                   # B,h,N,N  (N ~ 1024, cheap here)
            w = w / (w.sum(dim=-2, keepdim=True) + 1e-15)
            sal = w.mean(dim=1).sum(dim=-1)             # B,N; uniform attention -> 1
            height, width = self.spatial_shape
            if sal.shape[-1] != height * width:
                raise ValueError("SAG attention map does not match the latent grid")
            self.maps.append(sal.reshape(-1, 1, height, width))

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
        self._cfgpp_offset = None

    # the pipeline reads these off the transformer
    @property
    def config(self):
        return self.t.config

    @property
    def dtype(self):
        return self.t.dtype

    def _reset_if_new(self, kwargs):
        timestep = kwargs.get("timestep")
        timesteps = self.pipe.scheduler.timesteps
        if timestep is None or len(timesteps) == 0:
            return
        current = torch.as_tensor(timestep).reshape(-1)[0]
        first = torch.as_tensor(timesteps[0]) * self.t.config.timestep_scale
        if torch.isclose(current.float().cpu(), first.float().cpu()):
            self._step = 0
            self._prev_delta = None
            self._cfgpp_offset = None

    def _processor_map(self, rep):
        procs = self.t.attn_processors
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
        return dict(procs), new

    @staticmethod
    def _half_kwargs(kwargs, n, conditional):
        kw = dict(kwargs)
        for key in ("encoder_hidden_states", "encoder_attention_mask", "timestep"):
            if key in kw and torch.is_tensor(kw[key]) and kw[key].ndim > 0 and kw[key].shape[0] == 2 * n:
                kw[key] = kw[key][n:] if conditional else kw[key][:n]
        return kw

    def _perturbed(self, hidden_states, kwargs, n, conditional=True):
        """Run one extra forward with perturbed image self-attention."""
        m = self.method
        if m == "pag":
            rep = SanaPerturbAttnProcessor("identity", chunks=1)
        else:
            mode = "blur_orth" if m == "oseg" else "blur"
            rep = SanaPerturbAttnProcessor(mode, self.p.get("seg_blur_sigma", 10.0),
                                           chunks=1, spatial_shape=hidden_states.shape[-2:])
        orig, new = self._processor_map(rep)
        self.t.set_attn_processor(new)
        try:
            latent = hidden_states[n:] if conditional else hidden_states[:n]
            out = self.t(latent, **self._half_kwargs(kwargs, n, conditional))[0].float()
        finally:
            self.t.set_attn_processor(orig)
        return out

    def _base_with_saliency(self, hidden_states, kwargs):
        rep = SanaSAGAttnProcessor(hidden_states.shape[-2:])
        orig, new = self._processor_map(rep)
        self.t.set_attn_processor(new)
        try:
            out = self.t(hidden_states, **kwargs)[0].float()
        finally:
            self.t.set_attn_processor(orig)
        if not rep.maps:
            raise RuntimeError("no SANA self-attention layer selected for SAG")
        return out, torch.stack(rep.maps).mean(dim=0)

    def _sag_degraded(self, hidden_states, kwargs, n, uncond, saliency):
        sigma = self.pipe.scheduler.sigmas[self._step].to(uncond.device, torch.float32)
        if sigma >= 1:
            return uncond, torch.zeros_like(uncond)
        x = hidden_states[:n].float()
        x0 = x - sigma * uncond
        eps = x + (1.0 - sigma) * uncond
        ks = max(3, math.ceil(6 * self.p.get("sag_blur_sigma", 2.0)) + 1)
        blur = _gaussian_blur_2d(x0, ks, self.p.get("sag_blur_sigma", 2.0))
        mask = (saliency > 1.0).to(x0.dtype)
        delta = (blur - x0) * mask
        degraded = (1.0 - sigma) * (x0 + delta) + sigma * eps
        ptb = self.t(degraded.to(hidden_states.dtype),
                     **self._half_kwargs(kwargs, n, False))[0].float()
        return ptb, delta

    @property
    def gs(self) -> float:
        # taken from the live pipeline so it always matches what the caller passed
        return float(getattr(self.pipe, "guidance_scale", 1.0) or 1.0)

    def forward(self, hidden_states, **kwargs):
        self._reset_if_new(kwargs)
        m = self.method
        if m == "sag" and self.pipe.do_classifier_free_guidance:
            out, saliency = self._base_with_saliency(hidden_states, kwargs)
        else:
            out = self.t(hidden_states, **kwargs)[0].float()
        if not self.pipe.do_classifier_free_guidance or m == "no_cfg":
            return (out,)
        if hidden_states.shape[0] % 2:
            raise ValueError("SANA CFG expects unconditional and conditional halves")

        n = hidden_states.shape[0] // 2
        uncond, text = out[:n], out[n:]

        if m == "cfg":
            f = uncond + self.gs * (text - uncond)
        elif m == "cfg0s":
            f = cfg0s_combine(text, uncond, self.gs, self._step,
                              self.p.get("zero_steps", 0), self.p.get("use_zero_init", True))
        elif m == "apg":
            sigma = self.pipe.scheduler.sigmas[self._step].to(out.device, torch.float32)
            x = hidden_states[:n].float()
            x0_u, x0_c = x - sigma * uncond, x - sigma * text
            x0, self._prev_delta = apg_combine(
                x0_c, x0_u, self.gs, self.p.get("apg_eta", 0.0),
                self.p.get("apg_step_radius", 15.0), self.p.get("apg_momentum", -0.5),
                self._prev_delta)
            f = (x - x0) / sigma.clamp(min=1e-8)
        elif m == "tcfg":
            f = tcfg_combine(text, uncond, self.gs, self.p.get("tcfg_rank", 1))
        elif m == "cfgpp":
            # DPM-Solver++ 2M integrates unconditional x0 history. Relative to that
            # update, CFG++ Eq. 26 adds alpha_next * (x0_guided - x0_uncond).
            w = self.p.get("cfgpp_w", self.gs)
            sig = self.pipe.scheduler.sigmas
            s = sig[self._step].to(out.device, torch.float32)
            s_n = sig[self._step + 1].to(out.device, torch.float32)
            x = hidden_states[:n].float()
            x0_u, x0_t = x - s * uncond, x - s * text
            x0_g = x0_u + w * (x0_t - x0_u)
            self._cfgpp_offset = (1.0 - s_n) * (x0_g - x0_u)
            f = uncond
        elif m == "sag":
            ptb, delta = self._sag_degraded(hidden_states, kwargs, n, uncond, saliency)
            scale = self.p.get("ptb_scale", 3.0)
            f = uncond + self.gs * (text - uncond) + scale * (uncond - ptb - delta)
        elif m == "seg":
            ptb = self._perturbed(hidden_states, kwargs, n, conditional=False)
            scale = self.p.get("ptb_scale", 3.0)
            f = uncond + self.gs * (text - uncond) + scale * (uncond - ptb)
        elif m == "oseg":
            ptb_u = self._perturbed(hidden_states, kwargs, n, conditional=False)
            ptb_c = self._perturbed(hidden_states, kwargs, n, conditional=True)
            scale = self.p.get("ptb_scale", 3.0)
            f = text + (self.gs - 1.0) * (text - ptb_u) + scale * (text - ptb_c)
        elif m == "pag":
            ptb = self._perturbed(hidden_states, kwargs, n)
            scale = self.p.get("ptb_scale", 3.0)
            f = text + (self.gs - 1.0) * (text - uncond) + scale * (text - ptb)
        else:
            raise ValueError(f"unknown method: {m!r}")

        self._step += 1
        # invert the pipeline's CFG so it reconstructs f
        text_eff = uncond + (f - uncond) / self.gs
        return (torch.cat([uncond, text_eff], dim=0).to(out.dtype),)

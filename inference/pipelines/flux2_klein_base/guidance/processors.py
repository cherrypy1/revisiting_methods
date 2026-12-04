import math

import torch
import torch.nn.functional as F
from diffusers.models.attention_dispatch import dispatch_attention_fn
from diffusers.models.embeddings import apply_rotary_emb
from diffusers.models.transformers.transformer_flux2 import (
    Flux2AttnProcessor,
    Flux2ParallelSelfAttnProcessor,
    _flux2_kv_causal_attention,
    _get_qkv_projections,
)


def gaussian_blur(value, kernel_size, sigma):
    if sigma <= 0 or kernel_size <= 1:
        return value
    height, width = value.shape[-2:]
    maximum = min(height - (height % 2 - 1), width - (width % 2 - 1))
    kernel_size = min(kernel_size, maximum)
    radius = (kernel_size - 1) * 0.5
    x = torch.linspace(
        -radius,
        radius,
        steps=kernel_size,
        device=value.device,
        dtype=torch.float32,
    )
    kernel = torch.exp(-0.5 * (x / sigma).pow(2))
    kernel = (kernel / kernel.sum()).to(dtype=value.dtype)
    channels = value.shape[-3]
    kernel_x = kernel.view(1, 1, 1, kernel_size).expand(channels, 1, 1, kernel_size)
    kernel_y = kernel.view(1, 1, kernel_size, 1).expand(channels, 1, kernel_size, 1)
    padding = kernel_size // 2
    value = F.pad(value, [padding, padding, 0, 0], mode="reflect")
    value = F.conv2d(value, kernel_x, groups=channels)
    value = F.pad(value, [0, 0, padding, padding], mode="reflect")
    return F.conv2d(value, kernel_y, groups=channels)


def identity_mask(query, start, image_len, attention_mask):
    if image_len is None:
        return attention_mask
    end = start + image_len
    if start < 0 or end > query.shape[1]:
        return attention_mask
    mask = torch.zeros(
        (query.shape[1], query.shape[1]), device=query.device, dtype=query.dtype
    )
    mask[start:end, start:end] = float("-inf")
    index = torch.arange(start, end, device=query.device)
    mask[index, index] = 0
    return mask if attention_mask is None else attention_mask + mask


def blur_query(query, key, start, image_len, height, width, sigma, orthogonal=False):
    if image_len is None or height is None or width is None:
        return query
    if height * width != image_len:
        return query
    end = start + image_len
    if start < 0 or end > query.shape[1]:
        return query
    prefix = query[:, :start]
    image = query[:, start:end]
    suffix = query[:, end:]
    dtype = image.dtype
    if orthogonal:
        image_key = key[:, start:end]
        normalized = F.normalize(image_key.float(), p=2, dim=-1, eps=1e-6)
        image_float = image.float()
        parallel = (image_float * normalized).sum(dim=-1, keepdim=True) * normalized
        image = (image_float - parallel).to(dtype)
    batch, _, heads, dim = image.shape
    image = image.permute(0, 2, 3, 1).reshape(batch, heads * dim, height, width)
    if sigma > 9999:
        image = image.mean(dim=(-2, -1), keepdim=True).expand_as(image)
    else:
        kernel = math.ceil(6 * sigma)
        kernel = kernel + 1 - kernel % 2
        image = gaussian_blur(image, kernel, sigma)
    image = torch.nan_to_num(image, nan=0, posinf=0, neginf=0)
    image = image.reshape(batch, heads, dim, image_len).permute(0, 3, 1, 2)
    return torch.cat([prefix, image, suffix], dim=1)


def attention_with_probs(query, key, value, attention_mask, start, image_len):
    if image_len is None:
        return None, None
    end = start + image_len
    if start < 0 or end > query.shape[1]:
        return None, None
    query = query.transpose(1, 2)
    key = key.transpose(1, 2)
    value = value.transpose(1, 2)
    scores = torch.matmul(query, key.transpose(-1, -2)) * query.shape[-1] ** -0.5
    if attention_mask is not None:
        while attention_mask.ndim < scores.ndim:
            attention_mask = attention_mask.unsqueeze(0)
        scores = scores + attention_mask
    probs = scores.softmax(dim=-1)
    hidden = torch.matmul(probs.to(value.dtype), value)
    image_probs = probs[:, :, start:end, start:end]
    image_probs = image_probs / image_probs.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    return hidden.transpose(1, 2), image_probs.flatten(0, 1).detach()


def _method_values(mode, kwargs, default_text=0):
    if mode == "pag":
        return (
            kwargs.get("pag_image_seq_len"),
            None,
            None,
            kwargs.get("pag_text_seq_len", default_text),
        )
    if mode == "sag":
        return (
            kwargs.get("sag_image_seq_len"),
            kwargs.get("sag_image_height"),
            kwargs.get("sag_image_width"),
            kwargs.get("sag_text_seq_len", default_text),
        )
    return (
        kwargs.get("seg_image_seq_len"),
        kwargs.get("seg_image_height"),
        kwargs.get("seg_image_width"),
        kwargs.get("seg_text_seq_len", default_text),
    )


class GuidanceAttnProcessor(Flux2AttnProcessor):
    def __init__(self, mode, sigma=1):
        super().__init__()
        self.mode = mode
        self.sigma = sigma
        self.do_perturb = False
        self.do_record = False
        self.attention_probs = None

    def __call__(
        self,
        attn,
        hidden_states,
        encoder_hidden_states=None,
        attention_mask=None,
        image_rotary_emb=None,
        kv_cache=None,
        kv_cache_mode=None,
        num_ref_tokens=0,
        guidance_kwargs=None,
        **kwargs,
    ):
        batch = hidden_states.shape[0]
        query, key, value, text_query, text_key, text_value = _get_qkv_projections(
            attn, hidden_states, encoder_hidden_states
        )
        dim = key.shape[-1] // attn.heads
        query = query.view(batch, -1, attn.heads, dim)
        key = key.view(batch, -1, attn.heads, dim)
        value = value.view(batch, -1, attn.heads, dim)
        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)
        text_len = 0
        if encoder_hidden_states is not None and attn.added_kv_proj_dim is not None:
            text_len = encoder_hidden_states.shape[1]
            text_query = text_query.view(batch, -1, attn.heads, dim)
            text_key = text_key.view(batch, -1, attn.heads, dim)
            text_value = text_value.view(batch, -1, attn.heads, dim)
            if attn.norm_added_q is not None:
                text_query = attn.norm_added_q(text_query)
            if attn.norm_added_k is not None:
                text_key = attn.norm_added_k(text_key)
            query = torch.cat([text_query, query], dim=1)
            key = torch.cat([text_key, key], dim=1)
            value = torch.cat([text_value, value], dim=1)
        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)
        image_len, height, width, _ = _method_values(self.mode, guidance_kwargs or kwargs, text_len)
        start = text_len + (num_ref_tokens if kv_cache_mode == "extract" else 0)
        if self.mode == "pag" and self.do_perturb:
            attention_mask = identity_mask(query, start, image_len, attention_mask)
        elif self.mode in {"seg", "oseg"} and self.do_perturb:
            query = blur_query(
                query,
                key,
                start,
                image_len,
                height,
                width,
                self.sigma,
                orthogonal=self.mode == "oseg",
            )
        if kv_cache_mode == "extract" and kv_cache is not None and num_ref_tokens > 0:
            kv_cache.store(
                key[:, text_len : text_len + num_ref_tokens].clone(),
                value[:, text_len : text_len + num_ref_tokens].clone(),
            )
        backend = "native" if self.mode == "pag" and self.do_perturb else self._attention_backend
        if kv_cache_mode == "extract" and num_ref_tokens > 0:
            hidden_states = _flux2_kv_causal_attention(
                query, key, value, text_len, num_ref_tokens, backend=backend
            )
        elif kv_cache_mode == "cached" and kv_cache is not None:
            hidden_states = _flux2_kv_causal_attention(
                query, key, value, text_len, 0, kv_cache=kv_cache, backend=backend
            )
        elif self.mode == "sag" and self.do_record:
            hidden_states, self.attention_probs = attention_with_probs(
                query, key, value, attention_mask, start, image_len
            )
            if hidden_states is None:
                hidden_states = dispatch_attention_fn(
                    query,
                    key,
                    value,
                    attn_mask=attention_mask,
                    dropout_p=0,
                    is_causal=False,
                    backend=backend,
                    parallel_config=self._parallel_config,
                )
        else:
            hidden_states = dispatch_attention_fn(
                query,
                key,
                value,
                attn_mask=attention_mask,
                dropout_p=0,
                is_causal=False,
                backend=backend,
                parallel_config=self._parallel_config,
            )
        hidden_states = hidden_states.reshape(batch, -1, attn.heads * dim).to(query.dtype)
        if encoder_hidden_states is not None and attn.added_kv_proj_dim is not None:
            encoder_hidden_states = hidden_states[:, :text_len]
            hidden_states = hidden_states[:, text_len:]
            encoder_hidden_states = attn.to_add_out(encoder_hidden_states)
        hidden_states = attn.to_out[1](attn.to_out[0](hidden_states))
        if encoder_hidden_states is not None:
            return hidden_states, encoder_hidden_states
        return hidden_states


class GuidanceParallelAttnProcessor(Flux2ParallelSelfAttnProcessor):
    def __init__(self, mode, sigma=1):
        super().__init__()
        self.mode = mode
        self.sigma = sigma
        self.do_perturb = False
        self.do_record = False
        self.attention_probs = None

    def __call__(
        self,
        attn,
        hidden_states,
        attention_mask=None,
        image_rotary_emb=None,
        kv_cache=None,
        kv_cache_mode=None,
        num_ref_tokens=0,
        num_txt_tokens=0,
        guidance_kwargs=None,
        **kwargs,
    ):
        batch = hidden_states.shape[0]
        projected = attn.to_qkv_mlp_proj(hidden_states)
        qkv, mlp = torch.split(
            projected,
            [3 * attn.inner_dim, attn.mlp_hidden_dim * attn.mlp_mult_factor],
            dim=-1,
        )
        query, key, value = torch.chunk(qkv, 3, dim=-1)
        dim = key.shape[-1] // attn.heads
        query = query.view(batch, -1, attn.heads, dim)
        key = key.view(batch, -1, attn.heads, dim)
        value = value.view(batch, -1, attn.heads, dim)
        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)
        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)
        image_len, height, width, text_len = _method_values(
            self.mode, guidance_kwargs or kwargs, num_txt_tokens
        )
        start = text_len + (num_ref_tokens if kv_cache_mode == "extract" else 0)
        if self.mode == "pag" and self.do_perturb:
            attention_mask = identity_mask(query, start, image_len, attention_mask)
        elif self.mode in {"seg", "oseg"} and self.do_perturb:
            query = blur_query(
                query,
                key,
                start,
                image_len,
                height,
                width,
                self.sigma,
                orthogonal=self.mode == "oseg",
            )
        if kv_cache_mode == "extract" and kv_cache is not None and num_ref_tokens > 0:
            kv_cache.store(
                key[:, num_txt_tokens : num_txt_tokens + num_ref_tokens].clone(),
                value[:, num_txt_tokens : num_txt_tokens + num_ref_tokens].clone(),
            )
        backend = "native" if self.mode == "pag" and self.do_perturb else self._attention_backend
        if kv_cache_mode == "extract" and num_ref_tokens > 0:
            hidden_states = _flux2_kv_causal_attention(
                query, key, value, num_txt_tokens, num_ref_tokens, backend=backend
            )
        elif kv_cache_mode == "cached" and kv_cache is not None:
            hidden_states = _flux2_kv_causal_attention(
                query,
                key,
                value,
                num_txt_tokens,
                0,
                kv_cache=kv_cache,
                backend=backend,
            )
        elif self.mode == "sag" and self.do_record:
            hidden_states, self.attention_probs = attention_with_probs(
                query, key, value, attention_mask, start, image_len
            )
            if hidden_states is None:
                hidden_states = dispatch_attention_fn(
                    query,
                    key,
                    value,
                    attn_mask=attention_mask,
                    dropout_p=0,
                    is_causal=False,
                    backend=backend,
                    parallel_config=self._parallel_config,
                )
        else:
            hidden_states = dispatch_attention_fn(
                query,
                key,
                value,
                attn_mask=attention_mask,
                dropout_p=0,
                is_causal=False,
                backend=backend,
                parallel_config=self._parallel_config,
            )
        hidden_states = hidden_states.reshape(batch, -1, attn.heads * dim).to(query.dtype)
        mlp = attn.mlp_act_fn(mlp)
        return attn.to_out(torch.cat([hidden_states, mlp], dim=-1))

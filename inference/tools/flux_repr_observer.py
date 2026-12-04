"""Read-only instrumentation of native FLUX pipelines; forced CFG paths are explicit replay interventions."""
from __future__ import annotations

import contextlib
import hashlib
import importlib
import math
import sys
from pathlib import Path

SNAPSHOTS = (1, 3, 8, 15, 23, 30)
LAYERS = tuple([f"d{i}" for i in range(5)] + [f"s{i}" for i in range(20)])
BRANCH_CONDITIONING = {"cond": "positive", "pag": "positive", "oseg": "positive",
                       "uncond": "negative", "uncond_oseg": "negative",
                       "seg": "negative", "sag": "negative"}


def tensor_hash(value):
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def spatial_grid(image_ids):
    """Use FLUX image coordinates rather than guessing a square token layout."""
    ids = image_ids[0] if image_ids.ndim == 3 else image_ids
    rows, columns = ids[:, 1].long(), ids[:, 2].long()  # FLUX axes: T, H, W, L
    height, width = int(rows.max()) + 1, int(columns.max()) + 1
    if (height * width != len(ids) or not bool((rows * width + columns).equal(
            __import__("torch").arange(len(ids), device=ids.device)))):
        raise ValueError("unsupported FLUX image token ordering")
    return height, width


def query_grid(height, width, limit=32):
    import torch
    h, w = min(height, limit), min(width, limit)
    rows = ((torch.arange(h) + .5) * height / h).long().clamp_max(height - 1)
    cols = ((torch.arange(w) + .5) * width / w).long().clamp_max(width - 1)
    return (rows[:, None] * width + cols).flatten(), (h, w)


def effective_attention(query, key, mask, image_len, text_len, grid, word_indices,
                        prompt_indices, chunk=128):
    """Sample image queries, retain ALL keys in the actual attention denominator.

    Q/K are intercepted after native normalization, RoPE, blur and identity masks.
    No attention output used for generation is replaced or recomputed.
    """
    import torch
    if query.ndim != 4 or query.shape[0] != 1 or query.shape[1] != text_len + image_len:
        raise ValueError(f"unexpected attention shape: {tuple(query.shape)}")
    positions, small_grid = query_grid(*grid)
    positions = positions.to(query.device) + text_len
    keys = key.permute(0, 2, 1, 3).float()
    words, text_mass, prompt_mass = [], [], []
    for start in range(0, len(positions), chunk):
        indices = positions[start:start + chunk]
        q = query.index_select(1, indices).permute(0, 2, 1, 3).float()
        scores = q @ keys.transpose(-1, -2) * query.shape[-1] ** -.5
        if mask is not None:
            selected_mask = mask
            if mask.shape[-2] != 1:
                selected_mask = mask.index_select(-2, indices)
            scores = (scores.masked_fill(~selected_mask, float("-inf"))
                      if selected_mask.dtype == torch.bool else scores + selected_mask.float())
        attention = scores.softmax(-1)
        if not bool(torch.isfinite(attention).all()):
            raise ValueError("nonfinite attention probabilities")
        text_mass.append(attention[..., :text_len].sum(-1).cpu())
        if prompt_indices:
            prompt_mass.append(attention[..., prompt_indices].sum(-1).cpu())
        if word_indices:
            words.append(torch.stack([attention[..., group].sum(-1)
                                      for group in word_indices], dim=-2).cpu())
    result = {"grid": list(small_grid), "query_indices": (positions - text_len).cpu(),
              "text_mass_by_head": torch.cat(text_mass, -1).mean(-1)[0]}
    if prompt_mass:
        result["prompt_mass_by_head"] = torch.cat(prompt_mass, -1).mean(-1)[0]
    if words:
        maps = torch.cat(words, -1)[0]  # heads, words, sampled spatial queries
        normed = maps / maps.sum(-1, keepdim=True).clamp_min(1e-30)
        entropy = -(normed * normed.clamp_min(1e-30).log()).sum(-1)
        result.update(word_maps=maps.mean(0).reshape(len(word_indices), *small_grid),
                      word_mass_by_head=maps.mean(-1),
                      spatial_entropy_by_head=entropy / math.log(maps.shape[-1]))
    return result


class FluxObserver:
    def __init__(self, pipe, token_metadata, reference=None, snapshots=SNAPSHOTS):
        self.pipe, self.tokens, self.reference = pipe, token_metadata, reference
        self.snapshots = tuple(snapshots)
        self.step, self.branch, self.layer = 1, "outside", None
        self.rows, self.features, self.attention, self.latents = [], {}, {}, []
        self.hooks, self.patches = [], []
        self.grid, self.image_len, self.text_len = None, None, None
        self.expected_branches = {
            "Flux2KleinPAGPipeline": ("cond", "uncond", "pag"),
            "Flux2KleinSegPipeline": ("cond", "uncond", "seg"),
            "Flux2KleinSAGPipeline": ("cond", "uncond", "sag"),
            "Flux2KleinOSEGPipeline": ("cond", "uncond_oseg", "oseg"),
        }.get(type(pipe).__name__, ("cond", "uncond"))

    def _patch(self, obj, name, replacement):
        original = getattr(obj, name)
        self.patches.append((obj, name, original))
        setattr(obj, name, replacement)
        return original

    def _key(self, layer):
        return f"{self.step:02d}|{self.branch}|{layer}"

    def _capture_block(self, layer, output):
        import torch
        import torch.nn.functional as F
        if self.step not in self.snapshots:
            return
        candidates = [output] if isinstance(output, torch.Tensor) else list(output)
        candidates = [x for x in candidates if isinstance(x, torch.Tensor) and x.ndim == 3]
        if layer.startswith("d"):
            candidates = [x for x in candidates if x.shape[1] == self.image_len]
        else:
            candidates = [x[:, -self.image_len:] for x in candidates
                          if x.shape[1] == self.image_len + self.text_len]
        if len(candidates) != 1:
            raise ValueError(f"cannot identify image stream in block {layer}")
        value = candidates[0].detach()
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"nonfinite representation: {self._key(layer)}")
        height, width = self.grid
        image = value.transpose(1, 2).reshape(1, value.shape[-1], height, width).float()
        pooled = F.adaptive_avg_pool2d(image, (8, 8)).flatten(2).transpose(1, 2)[0]
        key = self._key(layer)
        if key in self.features:
            raise ValueError(f"duplicate block observation: {key}")
        self.features[key] = pooled.to(dtype=torch.float16, device="cpu")

    def _dispatch_wrapper(self, original):
        def dispatch(query, key, value, *args, **kwargs):
            output = original(query, key, value, *args, **kwargs)
            if self.step in self.snapshots and self.layer is not None:
                if args:
                    raise ValueError("unexpected positional attention options")
                if kwargs.get("is_causal", False):
                    raise ValueError("unexpected causal mask in text-to-image FLUX")
                self._capture_attention(query, key, kwargs.get("attn_mask"))
            return output
        return dispatch

    def _capture_attention(self, query, key, mask):
        if self.step not in self.snapshots or self.layer is None:
            return
        positive = BRANCH_CONDITIONING[self.branch] == "positive"
        record = effective_attention(
            query.detach(), key.detach(), mask, self.image_len, self.text_len, self.grid,
            self.tokens["word_indices"] if positive else [],
            self.tokens["prompt_indices"] if positive else [])
        k = self._key(self.layer)
        if k in self.attention:
            raise ValueError(f"duplicate attention observation: {k}")
        record["conditioning"] = BRANCH_CONDITIONING[self.branch]
        self.attention[k] = record

    def __enter__(self):
        import torch
        transformer = self.pipe.transformer
        original_forward = transformer.forward
        original_cache = transformer.cache_context
        original_step = self.pipe.scheduler.step

        def forward(*args, **kwargs):
            value = kwargs.get("hidden_states", args[0] if args else None)
            self.image_len = value.shape[1]
            self.text_len = kwargs["encoder_hidden_states"].shape[1]
            self.grid = spatial_grid(kwargs["img_ids"])
            if self.grid[0] * self.grid[1] != self.image_len:
                raise ValueError("image IDs and image stream have different lengths")
            self.layer = None
            return original_forward(*args, **kwargs)

        @contextlib.contextmanager
        def cache_context(name):
            previous = self.branch
            self.branch = str(name)
            try:
                with original_cache(name):
                    yield
            finally:
                self.branch, self.layer = previous, None

        def step(model_output, timestep, sample, *args, **kwargs):
            if not self.latents:
                self.latents.append(sample.detach().cpu().clone())
            if self.reference is not None:
                expected = self.reference["latents"][self.step - 1].to(sample)
                if not torch.equal(sample, expected):
                    raise ValueError(f"replay input is not the CFG state at step {self.step}")
            result = original_step(model_output, timestep, sample, *args, **kwargs)
            if not isinstance(result, tuple):
                raise ValueError("native FLUX scheduler must use return_dict=False")
            native_next = result[0]
            actual_next = (native_next if self.reference is None else
                           self.reference["latents"][self.step].to(native_next).clone())
            delta = native_next.float() - sample.float()
            if not bool(torch.isfinite(delta).all()):
                raise ValueError("nonfinite latent update")
            self.rows.append({"step": self.step, "timestep": float(timestep),
                              "update_rms": float(delta.square().mean().sqrt()),
                              "latent_rms": float(sample.float().square().mean().sqrt()),
                              "model_output_rms": float(model_output.float().square().mean().sqrt())})
            self.latents.append(actual_next.detach().cpu().clone())
            self.step += 1
            return (actual_next, *result[1:]) if self.reference is not None else result

        try:
            self._patch(transformer, "forward", forward)
            self._patch(transformer, "cache_context", cache_context)
            self._patch(self.pipe.scheduler, "step", step)
            blocks = [(f"d{i}", b) for i, b in enumerate(transformer.transformer_blocks)]
            blocks += [(f"s{i}", b) for i, b in enumerate(transformer.single_transformer_blocks)]
            if tuple(tag for tag, _ in blocks) != LAYERS:
                raise ValueError("expected FLUX.2 Klein's 5 dual and 20 single blocks")
            for tag, block in blocks:
                def pre_hook(module, inputs, tag=tag):
                    self.layer = tag
                def post_hook(module, inputs, output, tag=tag):
                    self._capture_block(tag, output)
                self.hooks.append(block.attn.register_forward_pre_hook(pre_hook))
                self.hooks.append(block.register_forward_hook(post_hook))
            modules = {importlib.import_module("diffusers.models.transformers.transformer_flux2"),
                       sys.modules[type(self.pipe).__module__]}
            for module in modules:
                if hasattr(module, "dispatch_attention_fn"):
                    self._patch(module, "dispatch_attention_fn",
                                self._dispatch_wrapper(module.dispatch_attention_fn))
                if hasattr(module, "_attention_with_probs"):
                    # Native SAG's saliency pass bypasses dispatch_attention_fn.
                    original_probs = module._attention_with_probs
                    def with_probs(query, key, value, attention_mask, start_index,
                                   image_seq_len, original=original_probs):
                        output = original(query, key, value, attention_mask,
                                          start_index, image_seq_len)
                        if output[0] is not None:
                            self._capture_attention(query, key, attention_mask)
                        return output
                    self._patch(module, "_attention_with_probs", with_probs)
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *args):
        for hook in reversed(self.hooks):
            hook.remove()
        for obj, name, original in reversed(self.patches):
            setattr(obj, name, original)
        self.hooks.clear()
        self.patches.clear()

    def payload(self):
        if len(self.rows) != 30 or len(self.latents) != 31:
            raise ValueError("expected all 30 sampling steps")
        for step in self.snapshots:
            for layer in LAYERS:
                for branch in self.expected_branches:
                    key = f"{step:02d}|{branch}|{layer}"
                    if key not in self.features or key not in self.attention:
                        raise ValueError(f"missing observation: {key}")
        if set(self.features) != set(self.attention):
            raise ValueError("block features and effective attention have different coverage")
        return {"schema": 1, "mode": "trajectory" if self.reference is None else "cfg_replay",
                "snapshots": list(self.snapshots), "layers": list(LAYERS),
                "feature_pool": [8, 8], "query_grid_max": 32,
                "initial_latent_sha256": tensor_hash(self.latents[0]),
                "tokens": self.tokens, "steps": self.rows, "features": self.features,
                "attention": self.attention, "latents": self.latents}

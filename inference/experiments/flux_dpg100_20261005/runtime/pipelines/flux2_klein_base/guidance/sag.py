import math

from .common import Term, install_processors


def install(transformer, layers):
    from .processors import GuidanceAttnProcessor, GuidanceParallelAttnProcessor

    return install_processors(
        transformer,
        layers,
        lambda: GuidanceAttnProcessor("sag"),
        lambda: GuidanceParallelAttnProcessor("sag"),
    )


def reset(processors, record=False):
    for processor in processors:
        processor.attention_probs = None
        processor.do_record = record


def merge(processors):
    import torch

    values = [p.attention_probs for p in processors if p.attention_probs is not None]
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    return torch.stack(values).mean(dim=0)


def expand(value, reference):
    value = value.to(device=reference.device, dtype=reference.dtype)
    if value.ndim > 0:
        value = value.view(-1, *([1] * (reference.ndim - 1)))
    return value


def degraded_latent(
    pipeline,
    latent,
    velocity,
    attention,
    map_size,
    sigma,
    latent_ids,
    blur_sigma,
    mask_threshold=1,
):
    import torch.nn.functional as F

    from .processors import gaussian_blur

    batch_heads, query_len, key_len = attention.shape
    batch, _, channels = latent.shape
    heads = batch_heads // batch
    mask = attention.reshape(batch, heads, query_len, key_len)
    mask = mask.mean(1).sum(1) > mask_threshold
    mask = mask.reshape(batch, map_size[0], map_size[1]).unsqueeze(1)
    mask = mask.repeat(1, channels, 1, 1).to(device=latent.device, dtype=latent.dtype)

    sigma_value = expand(sigma, latent)
    pred_x0 = latent - sigma_value * velocity
    pred_eps = latent + (1 - sigma_value) * velocity
    pred_x0 = pipeline._unpack_latents_with_ids(pred_x0, latent_ids, *map_size)
    pred_eps = pipeline._unpack_latents_with_ids(pred_eps, latent_ids, *map_size)
    mask = F.interpolate(mask, pred_x0.shape[-2:], mode="nearest")
    kernel = math.ceil(6 * blur_sigma)
    kernel = kernel + 1 - kernel % 2
    blurred = gaussian_blur(pred_x0, kernel, blur_sigma)
    changed = blurred * mask + pred_x0 * (1 - mask)
    sigma_value = expand(sigma, changed)
    changed = (1 - sigma_value) * changed + sigma_value * pred_eps
    return pipeline._pack_latents(changed)


def terms(positive, negative, degraded_negative, cfg_scale, sag_scale):
    return [
        Term(1 - cfg_scale + sag_scale, "negative", negative),
        Term(cfg_scale, "positive", positive),
        Term(-sag_scale, "negative", degraded_negative),
    ]

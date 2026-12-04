"""Small guidance helpers used by the SANA wrappers."""

import torch
import torch.nn.functional as F


def _flatten(t):
    return t.reshape(t.shape[0], -1)


def _project(a, b):
    af, bf = _flatten(a).float(), _flatten(b).float()
    coef = (af * bf).sum(dim=-1, keepdim=True) / (bf * bf).sum(dim=-1, keepdim=True).clamp(min=1e-8)
    parallel = coef.view(-1, *([1] * (a.ndim - 1))) * b
    return a - parallel, parallel


def apg_combine(pred_cond, pred_uncond, scale, eta, step_radius, momentum, prev_delta):
    delta = pred_cond - pred_uncond
    if momentum != 0.0 and prev_delta is not None:
        delta = delta + momentum * prev_delta
    new_prev = delta.detach()
    if step_radius is not None and step_radius > 0:
        norms = _flatten(delta).float().norm(dim=-1, keepdim=True).clamp(min=1e-8)
        clip = (norms.clamp(max=step_radius) / norms).view(-1, *([1] * (delta.ndim - 1)))
        delta = delta * clip
    orth, parallel = _project(delta, pred_cond)
    return pred_cond + (scale - 1.0) * (orth + eta * parallel), new_prev


def tcfg_combine(pred_cond, pred_uncond, scale, rank=1):
    batch = pred_cond.shape[0]
    stacked = torch.stack((pred_cond, pred_uncond), dim=1).float().reshape(batch, 2, -1)
    _, _, vh = torch.linalg.svd(stacked, full_matrices=False)
    keep = max(1, min(int(rank), vh.shape[1]))
    vh_keep = vh.clone()
    vh_keep[:, keep:] = 0.0
    uncond = pred_uncond.float().reshape(batch, 1, -1)
    projected = (uncond @ vh.transpose(-2, -1)) @ vh_keep
    pred_uncond_tan = projected.reshape_as(pred_uncond)
    return pred_uncond_tan + scale * (pred_cond - pred_uncond_tan)


def cfg0s_combine(pred_cond, pred_uncond, scale, current_step, zero_steps, use_zero_init):
    if use_zero_init and current_step < zero_steps:
        return torch.zeros_like(pred_cond)
    pf, uf = _flatten(pred_cond).float(), _flatten(pred_uncond).float()
    alpha = ((pf * uf).sum(dim=-1) / (uf * uf).sum(dim=-1).clamp(min=1e-8))
    alpha = alpha.view(-1, *([1] * (pred_cond.ndim - 1)))
    pred_uncond_opt = alpha * pred_uncond
    return pred_uncond_opt + scale * (pred_cond - pred_uncond_opt)


def _gaussian_blur_2d(img, kernel_size, sigma):
    """Separable 2D Gaussian blur, including rectangular latent grids."""
    side = min(img.shape[-2:])
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel_size = min(kernel_size, side if side % 2 else side - 1)
    if kernel_size < 3:
        return img
    half = (kernel_size - 1) * 0.5
    x = torch.linspace(-half, half, kernel_size, device=img.device, dtype=img.dtype)
    pdf = torch.exp(-0.5 * (x / sigma).pow(2))
    k1d = pdf / pdf.sum()
    k2d = torch.outer(k1d, k1d).expand(img.shape[-3], 1, -1, -1)
    img = F.pad(img, [kernel_size // 2] * 4, mode="reflect")
    return F.conv2d(img, k2d, groups=img.shape[-3])

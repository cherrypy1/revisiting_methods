from .cfg import terms
from .common import Term


def optimized_negative(positive, negative):
    import torch

    positive_flat = positive.float().reshape(positive.shape[0], -1)
    negative_flat = negative.float().reshape(negative.shape[0], -1)
    dot = torch.sum(positive_flat * negative_flat, dim=1, keepdim=True)
    norm = torch.sum(negative_flat**2, dim=1, keepdim=True) + 1e-8
    alpha = dot / norm
    alpha = alpha.view(positive.shape[0], *([1] * (positive.ndim - 1)))
    return negative * alpha.to(dtype=negative.dtype)


def cfg0s_terms(positive, negative, value, step, zero_steps=2, zero_init=True, optimize=True):
    if zero_init and step < zero_steps:
        return [Term(1, "positive", positive * 0)]
    if optimize:
        negative = optimized_negative(positive, negative)
    return terms(positive, negative, value)

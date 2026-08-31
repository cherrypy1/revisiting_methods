from .cfg import terms


def project(positive, negative, rank=1):
    import torch

    batch = positive.shape[0]
    dtype = negative.dtype
    stacked = torch.stack((positive, negative), dim=1).float().reshape(batch, 2, -1)
    _, _, vectors = torch.linalg.svd(stacked, full_matrices=False)
    keep = max(1, min(int(rank), vectors.shape[1]))
    changed = vectors.clone()
    changed[:, keep:, :] = 0
    flat = negative.float().reshape(batch, 1, -1)
    value = (flat @ vectors.transpose(-2, -1)) @ changed
    return value.reshape_as(negative).to(dtype=dtype)


def tcfg_terms(positive, negative, scale, rank=1, enabled=True):
    if enabled:
        negative = project(positive, negative, rank)
    return terms(positive, negative, scale)

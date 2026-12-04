def split(update, reference, eps=1e-8):
    import torch

    dims = tuple(range(1, update.ndim))
    norm = torch.linalg.vector_norm(reference, dim=dims, keepdim=True)
    unit = reference / norm.clamp_min(eps)
    parallel = (update * unit).sum(dim=dims, keepdim=True) * unit
    return update - parallel, parallel


def velocity(
    positive_latent,
    negative_latent,
    positive,
    negative,
    sigma,
    scale,
    eta=0,
    radius=0,
    momentum=-0.5,
    momentum_buffer=None,
    metadata=None,
):
    import torch

    shape = (1,) * positive.ndim
    sigma = sigma.reshape(shape)
    pos_latent = positive_latent.float()
    neg_latent = negative_latent.float()
    pred_positive = pos_latent - sigma * positive.float()
    pred_negative = neg_latent - sigma * negative.float()
    raw_update = pred_positive - pred_negative
    update = raw_update
    if momentum_buffer is not None and momentum != 0:
        update = update + momentum * momentum_buffer
    next_buffer = update.detach()
    if radius > 0:
        dims = tuple(range(1, update.ndim))
        norm = torch.linalg.vector_norm(update, dim=dims, keepdim=True)
        maximum = torch.as_tensor(radius, device=update.device, dtype=update.dtype)
        update = update * torch.clamp(maximum / norm.clamp_min(1e-8), max=1)
    orthogonal, parallel = split(update, pred_positive)
    projected = orthogonal + eta * parallel
    guided_update = (scale - 1) * projected
    guided = pred_positive + guided_update
    if metadata is not None:
        metadata.update(
            {
                "raw_update_norm": float(raw_update.norm().detach().cpu()),
                "momentum_update_norm": float(next_buffer.norm().detach().cpu()),
                "orthogonal_update_norm": float(orthogonal.norm().detach().cpu()),
                "parallel_update_norm": float(parallel.norm().detach().cpu()),
                "projected_update_norm": float(projected.norm().detach().cpu()),
                "guided_update_norm": float(guided_update.norm().detach().cpu()),
            }
        )
    result = ((pos_latent - guided) / sigma).to(dtype=positive.dtype)
    return result, next_buffer

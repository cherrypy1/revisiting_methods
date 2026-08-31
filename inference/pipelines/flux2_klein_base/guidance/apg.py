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
):
    import torch

    shape = (1,) * positive.ndim
    sigma = sigma.reshape(shape)
    pos_latent = positive_latent.float()
    neg_latent = negative_latent.float()
    pred_positive = pos_latent - sigma * positive.float()
    pred_negative = neg_latent - sigma * negative.float()
    update = pred_positive - pred_negative
    if momentum_buffer is not None and momentum != 0:
        update = update + momentum * momentum_buffer
    next_buffer = update.detach()
    if radius > 0:
        dims = tuple(range(1, update.ndim))
        norm = torch.linalg.vector_norm(update, dim=dims, keepdim=True)
        maximum = torch.as_tensor(radius, device=update.device, dtype=update.dtype)
        update = update * torch.clamp(maximum / norm.clamp_min(1e-8), max=1)
    orthogonal, parallel = split(update, pred_positive)
    guided = pred_positive + (scale - 1) * (orthogonal + eta * parallel)
    result = ((pos_latent - guided) / sigma).to(dtype=positive.dtype)
    return result, next_buffer

"""SANA oseg factory."""

from .methods import build

PARAMS = {'ptb_scale': 3.0, 'seg_blur_sigma': 10.0, 'applied_layers': [10]}


def pipeline(device):
    return build(device, "oseg", **PARAMS)

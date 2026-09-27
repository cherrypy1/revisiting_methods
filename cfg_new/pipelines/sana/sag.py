"""SANA sag factory."""

from .methods import build

PARAMS = {'ptb_scale': 0.5, 'sag_blur_sigma': 2.0, 'applied_layers': [10]}


def pipeline(device):
    return build(device, "sag", **PARAMS)

"""SANA sag factory."""

from .methods import build

PARAMS = {'ptb_scale': 0.4, 'sag_blur_sigma': 3.0, 'applied_layers': [10]}


def pipeline(device, pretrained=None):
    return build(device, "sag", pretrained=pretrained, **PARAMS)

"""SANA oseg factory."""

from .methods import build

PARAMS = {'ptb_scale': 0.7, 'seg_blur_sigma': 5.0, 'applied_layers': [10]}


def pipeline(device, pretrained=None):
    return build(device, "oseg", pretrained=pretrained, **PARAMS)

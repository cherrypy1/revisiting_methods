"""SANA seg factory."""

from .methods import build

PARAMS = {'ptb_scale': 2.0, 'seg_blur_sigma': 10.0, 'applied_layers': [10]}


def pipeline(device, pretrained=None):
    return build(device, "seg", pretrained=pretrained, **PARAMS)

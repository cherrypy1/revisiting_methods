"""SANA pag factory."""

from .methods import build

PARAMS = {'ptb_scale': 2.0, 'applied_layers': [10]}


def pipeline(device, pretrained=None):
    return build(device, "pag", pretrained=pretrained, **PARAMS)

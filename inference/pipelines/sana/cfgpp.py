"""SANA cfgpp factory."""

from .methods import build

PARAMS = {'cfgpp_w': 0.91}


def pipeline(device, pretrained=None):
    return build(device, "cfgpp", pretrained=pretrained, **PARAMS)

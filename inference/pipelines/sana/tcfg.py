"""SANA tcfg factory."""

from .methods import build

PARAMS = {'tcfg_rank': 1}


def pipeline(device, pretrained=None):
    return build(device, "tcfg", pretrained=pretrained, **PARAMS)

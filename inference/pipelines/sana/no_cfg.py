"""SANA no_cfg factory."""

from .methods import build

PARAMS = {}


def pipeline(device, pretrained=None):
    return build(device, "no_cfg", pretrained=pretrained, **PARAMS)

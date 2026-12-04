"""SANA cfg factory."""

from .methods import build

PARAMS = {}


def pipeline(device, pretrained=None):
    return build(device, "cfg", pretrained=pretrained, **PARAMS)

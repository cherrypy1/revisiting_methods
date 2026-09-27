"""SANA cfg factory."""

from .methods import build

PARAMS = {}


def pipeline(device):
    return build(device, "cfg", **PARAMS)

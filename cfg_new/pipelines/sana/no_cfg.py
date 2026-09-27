"""SANA no_cfg factory."""

from .methods import build

PARAMS = {}


def pipeline(device):
    return build(device, "no_cfg", **PARAMS)

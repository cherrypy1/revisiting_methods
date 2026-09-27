"""SANA cfgpp factory."""

from .methods import build

PARAMS = {'cfgpp_w': 0.6}


def pipeline(device):
    return build(device, "cfgpp", **PARAMS)

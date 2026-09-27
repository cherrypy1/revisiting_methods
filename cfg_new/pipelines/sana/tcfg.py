"""SANA tcfg factory."""

from .methods import build

PARAMS = {'tcfg_rank': 1}


def pipeline(device):
    return build(device, "tcfg", **PARAMS)

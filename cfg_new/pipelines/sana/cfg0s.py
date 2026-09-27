"""SANA cfg0s factory."""

from .methods import build

PARAMS = {'use_zero_init': True, 'zero_steps': 0}


def pipeline(device):
    return build(device, "cfg0s", **PARAMS)

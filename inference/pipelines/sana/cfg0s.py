"""SANA cfg0s factory."""

from .methods import build

PARAMS = {'use_zero_init': True, 'zero_steps': 2}


def pipeline(device, pretrained=None):
    return build(device, "cfg0s", pretrained=pretrained, **PARAMS)

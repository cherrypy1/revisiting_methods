"""SANA apg factory."""

from .methods import build

PARAMS = {'apg_eta': 0.0, 'apg_step_radius': 40.0, 'apg_momentum': -0.5}


def pipeline(device, pretrained=None):
    return build(device, "apg", pretrained=pretrained, **PARAMS)

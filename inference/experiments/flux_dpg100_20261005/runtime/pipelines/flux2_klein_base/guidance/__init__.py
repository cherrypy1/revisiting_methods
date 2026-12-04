from .common import Term, combine, flow_step, role_latents, routed_step

METHODS = {
    "no_cfg",
    "cfg",
    "cfgpp",
    "cfg0s",
    "apg",
    "tcfg",
    "pag",
    "sag",
    "seg",
    "oseg",
}

__all__ = ["METHODS", "Term", "combine", "flow_step", "role_latents", "routed_step"]

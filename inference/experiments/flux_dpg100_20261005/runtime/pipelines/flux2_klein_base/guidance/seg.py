from .common import Term, install_processors


def install(transformer, layers, sigma):
    from .processors import GuidanceAttnProcessor, GuidanceParallelAttnProcessor

    return install_processors(
        transformer,
        layers,
        lambda: GuidanceAttnProcessor("seg", sigma),
        lambda: GuidanceParallelAttnProcessor("seg", sigma),
    )


def terms(positive, negative, perturbed_negative, cfg_scale, seg_scale):
    return [
        Term(1 - cfg_scale + seg_scale, "negative", negative),
        Term(cfg_scale, "positive", positive),
        Term(-seg_scale, "negative", perturbed_negative),
    ]

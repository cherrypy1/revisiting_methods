from .common import Term, install_processors


def install(transformer, layers, sigma):
    from .processors import GuidanceAttnProcessor, GuidanceParallelAttnProcessor

    return install_processors(
        transformer,
        layers,
        lambda: GuidanceAttnProcessor("oseg", sigma),
        lambda: GuidanceParallelAttnProcessor("oseg", sigma),
    )


def terms(positive, perturbed_negative, perturbed_positive, cfg_scale, oseg_scale):
    return [
        Term(cfg_scale + oseg_scale, "positive", positive),
        Term(1 - cfg_scale, "negative", perturbed_negative),
        Term(-oseg_scale, "positive", perturbed_positive),
    ]

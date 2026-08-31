from .common import Term, install_processors


def install(transformer, layers):
    from .processors import GuidanceAttnProcessor, GuidanceParallelAttnProcessor

    return install_processors(
        transformer,
        layers,
        lambda: GuidanceAttnProcessor("pag"),
        lambda: GuidanceParallelAttnProcessor("pag"),
    )


def terms(positive, negative, perturbed_positive, cfg_scale, pag_scale):
    return [
        Term(1 - cfg_scale, "negative", negative),
        Term(cfg_scale + pag_scale, "positive", positive),
        Term(-pag_scale, "positive", perturbed_positive),
    ]

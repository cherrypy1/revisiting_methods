from .common import Term


def terms(positive, negative, scale):
    return [
        Term(1 - scale, "negative", negative),
        Term(scale, "positive", positive),
    ]

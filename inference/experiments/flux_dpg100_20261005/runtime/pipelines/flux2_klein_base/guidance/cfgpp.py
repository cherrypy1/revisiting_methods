from .cfg import terms


def scale(value, sigma, sigma_next):
    return value * sigma * (1 - sigma_next) / (sigma - sigma_next)


def cfgpp_terms(positive, negative, value, sigma, sigma_next):
    return terms(positive, negative, scale(value, sigma, sigma_next))

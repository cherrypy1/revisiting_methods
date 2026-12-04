from dataclasses import dataclass


@dataclass(frozen=True)
class Term:
    coefficient: object
    role: str
    velocity: object


def combine(terms):
    terms = list(terms)
    if not terms:
        raise ValueError("guidance produced no terms")
    value = terms[0].coefficient * terms[0].velocity
    for term in terms[1:]:
        value = value + term.coefficient * term.velocity
    return value


def flow_step(sample, velocity, sigma, sigma_next):
    sample_value = sample.float() if hasattr(sample, "float") else sample
    velocity_value = velocity.float() if hasattr(velocity, "float") else velocity
    value = sample_value + (sigma_next - sigma) * velocity_value
    dtype = getattr(velocity, "dtype", None)
    return value.to(dtype=dtype) if dtype is not None and hasattr(value, "to") else value


def routed_step(terms, latents, sigma, sigma_next):
    terms = list(terms)
    if not terms:
        raise ValueError("guidance produced no terms")
    first = terms[0]
    value = first.coefficient * flow_step(
        latents[first.role], first.velocity, sigma, sigma_next
    )
    for term in terms[1:]:
        value = value + term.coefficient * flow_step(
            latents[term.role], term.velocity, sigma, sigma_next
        )
    return value


def role_latents(latent, delta, mode):
    if mode == "off":
        return {"positive": latent, "negative": latent}
    if mode == "latent":
        changed = latent + delta
        return {"positive": changed, "negative": changed}
    if mode == "positive":
        return {"positive": latent + delta, "negative": latent}
    if mode == "negative":
        return {"positive": latent, "negative": latent - delta}
    raise ValueError(f"unknown Attend-and-Excite mode: {mode}")


class ProcessorSet:
    def __init__(self, transformer, original, names):
        self.transformer = transformer
        self.original = original
        self.names = names

    @property
    def active(self):
        current = self.transformer.attn_processors
        return [current[name] for name in self.names if name in current]

    def restore(self):
        self.transformer.set_attn_processor(self.original)


def expand_layers(layers):
    if layers is None:
        return None
    out = set()
    for name in layers:
        if ".." not in name:
            out.add(name)
            continue
        prefix = name[0]
        ends = name[1:].split("..", 1)
        if ends[1].startswith(prefix):
            ends[1] = ends[1][1:]
        start, end = int(ends[0]), int(ends[1])
        step = 1 if end >= start else -1
        for index in range(start, end + step, step):
            out.add(f"{prefix}{index}")
    return out


def install_processors(transformer, layers, double_factory, single_factory):
    layers = expand_layers(layers)
    original = transformer.attn_processors.copy()
    processors = transformer.attn_processors.copy()
    selected = []
    for name, old in list(processors.items()):
        parts = name.split(".")
        if len(parts) < 2:
            continue
        try:
            number = int(parts[1])
        except ValueError:
            continue
        if parts[0] == "transformer_blocks":
            tag = f"d{number}"
            new = double_factory()
        elif parts[0] == "single_transformer_blocks":
            tag = f"s{number}"
            new = single_factory()
        else:
            continue
        new._attention_backend = getattr(old, "_attention_backend", None)
        new._parallel_config = getattr(old, "_parallel_config", None)
        processors[name] = new
        if layers is None or tag in layers:
            selected.append(name)
    try:
        transformer.set_attn_processor(processors)
    except Exception:
        transformer.set_attn_processor(original)
        raise
    if not selected:
        transformer.set_attn_processor(original)
        raise ValueError(f"no attention layers matched {sorted(layers or [])}")
    return ProcessorSet(transformer, original, selected)

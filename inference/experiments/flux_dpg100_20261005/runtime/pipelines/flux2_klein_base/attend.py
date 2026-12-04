import inspect
import math
from dataclasses import dataclass


ACTIVE_LAST_STEP = 14
THRESHOLDS = {0: 0.05, 6: 0.5, 12: 0.8}
NLP = None


@dataclass(frozen=True)
class Subject:
    text: str
    start: int
    end: int


@dataclass
class PromptTokens:
    prompt: str
    subjects: list
    token_positions: list
    token_ids: list
    token_text: list
    token_spans: list
    groups: list

    def metadata(self):
        out = []
        for subject, group in zip(self.subjects, self.groups):
            out.append(
                {
                    "text": subject.text,
                    "span": [subject.start, subject.end],
                    "token_positions": [self.token_positions[i] for i in group],
                    "token_ids": [self.token_ids[i] for i in group],
                    "tokens": [self.token_text[i] for i in group],
                }
            )
        return out


def parse_prompt(prompt, nlp=None):
    if nlp is None:
        import spacy

        global NLP
        if NLP is None:
            NLP = spacy.load("en_core_web_sm")
        nlp = NLP
    return nlp(prompt)


def extract_subjects(prompt, phrases=None, nlp=None):
    if phrases is not None:
        subjects = []
        starts = {}
        for phrase in phrases:
            start = prompt.find(phrase, starts.get(phrase, 0))
            if start < 0:
                raise ValueError(f"subject phrase {phrase!r} is absent from the prompt")
            starts[phrase] = start + len(phrase)
            subjects.append(Subject(phrase, start, start + len(phrase)))
        return subjects

    doc = parse_prompt(prompt, nlp)
    roots = []
    try:
        roots = [chunk.root for chunk in doc.noun_chunks]
    except (AttributeError, NotImplementedError, ValueError):
        pass
    if not roots:
        roots = [token for token in doc if token.pos_ in {"NOUN", "PROPN"}]
    out = []
    seen = set()
    for token in roots:
        if token.pos_ not in {"NOUN", "PROPN"}:
            continue
        span = (int(token.idx), int(token.idx + len(token.text)))
        if span in seen:
            continue
        seen.add(span)
        out.append(Subject(token.text, *span))
    return out


def prompt_tokens(tokenizer, prompt, subjects, max_length=512):
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prompt_start = text.find(prompt)
    if prompt_start < 0:
        raise ValueError("prompt is absent from its chat template")
    encoded = tokenizer(
        text,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_offsets_mapping=True,
    )
    ids = encoded["input_ids"]
    offsets = encoded["offset_mapping"]
    mask = encoded.get("attention_mask", [1] * len(ids))
    if ids and isinstance(ids[0], list):
        ids, offsets, mask = ids[0], offsets[0], mask[0]
    prompt_end = prompt_start + len(prompt)
    positions = []
    kept_ids = []
    kept_offsets = []
    for index, (offset, enabled) in enumerate(zip(offsets, mask)):
        start, end = int(offset[0]), int(offset[1])
        if enabled and end > start and start < prompt_end and end > prompt_start:
            positions.append(index)
            kept_ids.append(int(ids[index]))
            kept_offsets.append((start, end))
    groups = []
    for subject in subjects:
        start = prompt_start + subject.start
        end = prompt_start + subject.end
        group = [i for i, span in enumerate(kept_offsets) if span[0] < end and span[1] > start]
        if not group:
            raise ValueError(f"subject {subject.text!r} was truncated or not tokenized")
        groups.append(group)
    token_text = tokenizer.convert_ids_to_tokens(kept_ids)
    token_spans = [
        (max(0, start - prompt_start), min(len(prompt), end - prompt_start))
        for start, end in kept_offsets
    ]
    return PromptTokens(
        prompt,
        subjects,
        positions,
        kept_ids,
        token_text,
        token_spans,
        groups,
    )


def gaussian_smooth(maps, height, width, sigma=0.5):
    import torch
    import torch.nn.functional as F

    batch, image_tokens, tokens = maps.shape
    if image_tokens != height * width:
        raise ValueError(f"attention map has {image_tokens} pixels, expected {height * width}")
    kernel = torch.as_tensor(gaussian_weights(sigma), device=maps.device)
    kernel = (kernel[:, None] * kernel[None, :]).to(dtype=maps.dtype)
    weight = kernel.view(1, 1, 3, 3).repeat(tokens, 1, 1, 1)
    value = maps.permute(0, 2, 1).reshape(batch, tokens, height, width)
    value = F.pad(value, (1, 1, 1, 1), mode="reflect")
    value = F.conv2d(value, weight, groups=tokens)
    return value.reshape(batch, tokens, image_tokens).permute(0, 2, 1)


def gaussian_weights(sigma=0.5):
    values = [math.exp(-(x**2) / (2 * sigma**2)) for x in (-1, 0, 1)]
    total = sum(values)
    return [value / total for value in values]


def dominant_tokens(attention, groups, height, width):
    import torch

    smoothed = gaussian_smooth(attention, height, width)
    maxima = smoothed.amax(dim=1)
    scores = []
    dominant = []
    for group in groups:
        columns = torch.as_tensor(group, device=attention.device, dtype=torch.long)
        values = maxima.index_select(1, columns)
        best = values.mean(0).argmax()
        column = int(columns[best].item())
        dominant.append(column)
        scores.append(maxima[:, column])
    return torch.stack(scores, dim=1), dominant


def attention_loss(attention, groups, height, width):
    scores, dominant = dominant_tokens(attention, groups, height, width)
    loss = (1 - scores).amax()
    return loss, scores.detach(), dominant


def step_size(step, last_step=ACTIVE_LAST_STEP):
    return 20 - 10 * step / last_step


class ProbeComplete(Exception):
    pass


class AttentionStore:
    def __init__(self):
        self.maps = []

    def add(self, value):
        self.maps.append(value)

    def value(self):
        import torch

        if not self.maps:
            raise RuntimeError("attention probe collected no maps")
        value = torch.stack(self.maps).mean(0)
        return torch.softmax(value * 100, dim=-1)


def _call(processor, attn, values):
    params = inspect.signature(processor.__call__).parameters
    if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        values = {key: value for key, value in values.items() if key in params}
    return processor(attn, **values)


class Flux2AttentionProbe:
    def __init__(self, original, store, token_indices, image_len, stop=False):
        self.original = original
        self.store = store
        self.token_indices = token_indices
        self.image_len = image_len
        self.stop = stop
        self._attention_backend = getattr(original, "_attention_backend", None)
        self._parallel_config = getattr(original, "_parallel_config", None)

    def __call__(
        self,
        attn,
        hidden_states,
        encoder_hidden_states=None,
        attention_mask=None,
        image_rotary_emb=None,
        **kwargs,
    ):
        import torch
        from diffusers.models.embeddings import apply_rotary_emb
        from diffusers.models.transformers.transformer_flux2 import _get_qkv_projections

        batch = hidden_states.shape[0]
        query, key, _, text_query, text_key, _ = _get_qkv_projections(
            attn, hidden_states, encoder_hidden_states
        )
        dim = key.shape[-1] // attn.heads
        query = query.view(batch, -1, attn.heads, dim)
        key = key.view(batch, -1, attn.heads, dim)
        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)
        text_len = 0
        if encoder_hidden_states is not None and attn.added_kv_proj_dim is not None:
            text_len = encoder_hidden_states.shape[1]
            text_query = text_query.view(batch, -1, attn.heads, dim)
            text_key = text_key.view(batch, -1, attn.heads, dim)
            if attn.norm_added_q is not None:
                text_query = attn.norm_added_q(text_query)
            if attn.norm_added_k is not None:
                text_key = attn.norm_added_k(text_key)
            query = torch.cat([text_query, query], dim=1)
            key = torch.cat([text_key, key], dim=1)
        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)
        if text_len == 0:
            raise RuntimeError("attention probe found no text keys")
        indices = torch.as_tensor(self.token_indices, device=key.device, dtype=torch.long)
        if indices.numel() == 0 or int(indices.max()) >= text_len:
            raise ValueError("prompt token indices are outside the text sequence")
        image_query = query[:, text_len : text_len + self.image_len].transpose(1, 2)
        text_keys = key[:, :text_len].transpose(1, 2)
        scores = torch.matmul(image_query, text_keys.transpose(-1, -2)) * dim**-0.5
        attention = scores.softmax(dim=-1).index_select(-1, indices)
        self.store.add(attention.mean(dim=1))
        if self.stop:
            raise ProbeComplete
        values = {
            "hidden_states": hidden_states,
            "encoder_hidden_states": encoder_hidden_states,
            "attention_mask": attention_mask,
            "image_rotary_emb": image_rotary_emb,
            **kwargs,
        }
        return _call(self.original, attn, values)


class ProbeProcessors:
    def __init__(self, transformer, token_indices, image_len):
        self.transformer = transformer
        self.original = transformer.attn_processors.copy()
        self.store = AttentionStore()
        processors = transformer.attn_processors.copy()
        found = set()
        for name, processor in list(processors.items()):
            parts = name.split(".")
            if len(parts) < 2 or parts[0] != "transformer_blocks":
                continue
            try:
                number = int(parts[1])
            except ValueError:
                continue
            if number <= 4:
                processors[name] = Flux2AttentionProbe(
                    processor, self.store, token_indices, image_len, number == 4
                )
                found.add(number)
        if found != set(range(5)):
            raise ValueError(f"expected attention layers d0..d4, found {sorted(found)}")
        try:
            transformer.set_attn_processor(processors)
        except Exception:
            transformer.set_attn_processor(self.original)
            raise

    def restore(self):
        self.transformer.set_attn_processor(self.original)


def probe(transformer, token_indices, image_len, call):
    processors = ProbeProcessors(transformer, token_indices, image_len)
    try:
        try:
            call()
        except ProbeComplete:
            pass
        return processors.store.value()
    finally:
        processors.restore()


def attend_step(latent, step, tokens, height, width, probe_fn, max_refinement=20):
    import torch

    if step > ACTIVE_LAST_STEP or not tokens.groups:
        return latent, None
    size = step_size(step)
    current = latent.detach()
    losses = []
    refinements = 0
    last = None

    def evaluate(value):
        work = value.detach().requires_grad_(True)
        attention = probe_fn(work)
        loss, scores, dominant = attention_loss(attention, tokens.groups, height, width)
        gradient = torch.autograd.grad(loss, work)[0]
        record = {
            "loss": float(loss.detach().cpu()),
            "scores": [float(v) for v in scores.mean(0).cpu()],
            "dominant": dominant,
        }
        return work, loss, gradient, record

    threshold = THRESHOLDS.get(step)
    if threshold is not None:
        for _ in range(max_refinement):
            work, loss, gradient, last = evaluate(current)
            losses.append(last)
            if float(loss.detach().cpu()) <= 1 - threshold:
                break
            current = (work - size * gradient).detach()
            refinements += 1

    work, loss, gradient, last = evaluate(current)
    losses.append(last)
    current = (work - size * gradient).detach()
    dominant = []
    for subject, column in zip(tokens.subjects, last["dominant"]):
        dominant.append(
            {
                "subject": subject.text,
                "token_position": tokens.token_positions[column],
                "token_id": tokens.token_ids[column],
                "token": tokens.token_text[column],
            }
        )
    return current, {
        "step": step,
        "step_size": size,
        "threshold": threshold,
        "refinement_iterations": refinements,
        "losses": losses,
        "dominant_tokens": dominant,
    }

import math
from dataclasses import dataclass

from .attend import (
    ACTIVE_LAST_STEP,
    THRESHOLDS,
    Subject,
    attention_loss,
    dominant_tokens,
    gaussian_weights,
    parse_prompt,
    step_size,
)


MODIFIERS = {"amod", "compound", "nummod", "poss"}
OBJECTIVES = {
    "adaptive_pcgrad",
    "adaptive_need",
    "adaptive_curriculum",
    "joint",
}


@dataclass(frozen=True)
class SemanticGroup:
    root: Subject
    members: tuple


@dataclass
class SemanticTokens:
    groups: list
    members: list

    def metadata(self, tokens):
        out = []
        for label, (members, groups) in enumerate(zip(self.members, self.groups)):
            values = []
            for member, columns in zip(members, groups):
                values.append(
                    {
                        "text": member.text,
                        "span": [member.start, member.end],
                        "token_positions": [tokens.token_positions[i] for i in columns],
                        "token_ids": [tokens.token_ids[i] for i in columns],
                        "tokens": [tokens.token_text[i] for i in columns],
                    }
                )
            out.append({"label": label, "root": members[-1].text, "members": values})
        return out


@dataclass
class PreviousMaps:
    embeddings: object
    labels: object


def manual_semantic_groups(prompt, token_groups):
    if not isinstance(token_groups, list) or not token_groups:
        raise ValueError("manual token_groups must be a non-empty list")
    result = []
    cursor = 0
    for group_index, group in enumerate(token_groups):
        if not isinstance(group, list) or not group:
            raise ValueError(f"token group {group_index} is empty")
        members = []
        for phrase in group:
            if not isinstance(phrase, str) or not phrase:
                raise ValueError(f"token group {group_index} contains an invalid phrase")
            start = prompt.find(phrase, cursor)
            if start < 0:
                raise ValueError(
                    f"manual token phrase {phrase!r} is absent after character {cursor}"
                )
            end = start + len(phrase)
            members.append(Subject(phrase, start, end))
            cursor = end
        result.append(SemanticGroup(members[-1], tuple(members)))
    return result


def extract_semantic_groups(prompt, nlp=None):
    doc = parse_prompt(prompt, nlp)
    try:
        chunks = list(doc.noun_chunks)
    except (AttributeError, NotImplementedError, ValueError):
        chunks = []
    if not chunks:
        chunks = [token for token in doc if token.pos_ in {"NOUN", "PROPN"}]

    out = []
    seen = set()
    for chunk in chunks:
        root = getattr(chunk, "root", chunk)
        if root.pos_ not in {"NOUN", "PROPN"}:
            continue
        root_span = (int(root.idx), int(root.idx + len(root.text)))
        if root_span in seen:
            continue
        seen.add(root_span)
        try:
            values = list(chunk)
        except TypeError:
            values = [root, *list(getattr(root, "children", []))]
        members = []
        spans = set()
        for token in values:
            span = (int(token.idx), int(token.idx + len(token.text)))
            if span != root_span and getattr(token, "dep_", "") not in MODIFIERS:
                continue
            if span in spans:
                continue
            spans.add(span)
            members.append(Subject(token.text, *span))
        if root_span not in spans:
            members.append(Subject(root.text, *root_span))
        members.sort(key=lambda member: (member.start, member.end))
        root_subject = Subject(root.text, *root_span)
        members = [member for member in members if member != root_subject] + [root_subject]
        out.append(SemanticGroup(root_subject, tuple(members)))
    return out


def map_semantic_tokens(tokens, semantic_groups):
    groups = []
    members = []
    for semantic in semantic_groups:
        mapped = []
        for member in semantic.members:
            columns = [
                index
                for index, span in enumerate(tokens.token_spans)
                if span[0] < member.end and span[1] > member.start
            ]
            if not columns:
                raise ValueError(f"semantic token {member.text!r} was truncated or not tokenized")
            mapped.append(columns)
        groups.append(mapped)
        members.append(list(semantic.members))
    return SemanticTokens(groups, members)


def _flat_groups(semantic):
    groups = []
    labels = []
    members = []
    for label, (semantic_members, token_groups) in enumerate(
        zip(semantic.members, semantic.groups)
    ):
        for member, token_group in zip(semantic_members, token_groups):
            groups.append(token_group)
            labels.append(label)
            members.append(member)
    return groups, labels, members


def conform_features(attention, semantic, height, width):
    import torch
    import torch.nn.functional as F

    if attention.shape[0] != 1:
        raise ValueError("CONFORM currently requires one image")
    groups, labels, members = _flat_groups(semantic)
    if not groups:
        empty = attention.new_empty((0, 16 * 16))
        return empty, torch.empty(0, device=attention.device, dtype=torch.long), [], [], []
    scores, columns = dominant_tokens(attention, groups, height, width)
    index = torch.as_tensor(columns, device=attention.device, dtype=torch.long)
    maps = attention.index_select(2, index).permute(0, 2, 1)
    maps = maps.reshape(len(columns), 1, height, width)
    maps = F.adaptive_avg_pool2d(maps, (16, 16))
    values = torch.as_tensor(gaussian_weights(0.5), device=maps.device)
    kernel = (values[:, None] * values[None, :]).to(maps.dtype).view(1, 1, 3, 3)
    maps = F.pad(maps, (1, 1, 1, 1), mode="reflect")
    maps = F.conv2d(maps, kernel)
    labels = torch.as_tensor(labels, device=attention.device, dtype=torch.long)
    return maps.flatten(1), labels, columns, scores[0].detach(), members


def info_nce(embeddings, labels, temperature=0.5):
    import torch
    import torch.nn.functional as F

    if embeddings.shape[0] < 2:
        return embeddings.sum() * 0, 0, 0
    values = F.normalize(embeddings.float(), dim=1)
    similarity = values @ values.T / temperature
    losses = []
    max_negatives = 0
    for anchor in range(len(labels)):
        same = labels == labels[anchor]
        same[anchor] = False
        positives = torch.where(same)[0]
        negatives = torch.where(labels != labels[anchor])[0]
        max_negatives = max(max_negatives, int(negatives.numel()))
        if positives.numel() == 0 or negatives.numel() == 0:
            continue
        for positive in positives:
            logits = torch.cat(
                [similarity[anchor, positive].reshape(1), similarity[anchor, negatives]]
            )
            losses.append(torch.logsumexp(logits, dim=0) - logits[0])
    if not losses:
        return embeddings.sum() * 0, max_negatives, 0
    return torch.stack(losses).mean(), max_negatives, len(losses)


def contrastive_loss(embeddings, labels, previous=None, temperature=0.5):
    if previous is not None:
        import torch

        embeddings = torch.cat([embeddings, previous.embeddings], dim=0)
        labels = torch.cat([labels, previous.labels], dim=0)
    return info_nce(embeddings, labels, temperature)


def save_previous(embeddings, labels):
    return PreviousMaps(embeddings.detach(), labels.detach())


def _number(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().item()
    return float(value)


def need_weights(attend_loss, conform_loss, negatives, cutoff=0.05):
    attend_need = max(0, min(1, _number(attend_loss)))
    conform_need = 0
    if negatives > 0:
        conform_need = max(
            0,
            min(1, _number(conform_loss) / math.log1p(negatives)),
        )
    if attend_need < cutoff:
        attend_need = 0
    if conform_need < cutoff:
        conform_need = 0
    total = attend_need + conform_need
    if total == 0:
        return 0, 0, attend_need, conform_need
    return attend_need / total, conform_need / total, attend_need, conform_need


def curriculum_weights(step):
    if step <= 4:
        return 1, 0
    if step <= 9:
        return 0.5, 0.5
    return 0.25, 0.75


def project_conflict(protected, other, eps=1e-12):
    dot = (protected * other).sum()
    if _number(dot) < 0:
        other = other - dot / protected.square().sum().clamp_min(eps) * protected
    return other


def gradient_cosine(first, second, eps=1e-12):
    first = first.float()
    second = second.float()
    dot = (first * second).sum()
    norm = first.norm() * second.norm()
    if _number(norm) <= eps:
        return 0
    return _number(dot / norm)


def adaptive_gradient(
    attend_gradient,
    conform_gradient,
    objective,
    attend_loss,
    conform_loss,
    negatives,
    step,
):
    dtype = attend_gradient.dtype
    attend_gradient = attend_gradient.float()
    conform_gradient = conform_gradient.float()
    attend_norm = attend_gradient.norm()
    conform_norm = conform_gradient.norm()
    attend_unit = attend_gradient / attend_norm.clamp_min(1e-12)
    conform_unit = conform_gradient / conform_norm.clamp_min(1e-12)

    attend_need = _number(attend_loss)
    conform_need = 0
    if objective == "adaptive_need":
        a_weight, c_weight, attend_need, conform_need = need_weights(
            attend_loss, conform_loss, negatives
        )
    elif objective == "adaptive_curriculum":
        a_weight, c_weight = curriculum_weights(step)
    else:
        a_weight, c_weight = 0.5, 0.5

    cosine = gradient_cosine(attend_gradient, conform_gradient)
    if cosine < 0 and a_weight and c_weight:
        if objective == "adaptive_need" and conform_need > attend_need:
            attend_unit = project_conflict(conform_unit, attend_unit)
        else:
            conform_unit = project_conflict(attend_unit, conform_unit)

    direction = a_weight * attend_unit + c_weight * conform_unit
    target = attend_norm if _number(attend_norm) > 1e-12 else conform_norm
    direction_norm = direction.norm()
    if _number(direction_norm) > 1e-12:
        direction = direction / direction_norm * target
    else:
        direction = direction * 0
    return direction.to(dtype), {
        "attend_weight": a_weight,
        "conform_weight": c_weight,
        "attend_need": attend_need,
        "conform_need": conform_need,
        "gradient_cosine": cosine,
    }


def joint_gradient(attend_gradient, conform_gradient, weight):
    return attend_gradient + weight * conform_gradient


def _norm(value):
    return _number(value.float().norm())


def _dominant_metadata(tokens, semantic, attend_columns, conform_columns):
    attend = []
    for subject, column in zip(tokens.subjects, attend_columns):
        attend.append(
            {
                "subject": subject.text,
                "token_position": tokens.token_positions[column],
                "token_id": tokens.token_ids[column],
                "token": tokens.token_text[column],
            }
        )
    _, labels, members = _flat_groups(semantic)
    conform = []
    for label, member, column in zip(labels, members, conform_columns):
        conform.append(
            {
                "label": label,
                "member": member.text,
                "token_position": tokens.token_positions[column],
                "token_id": tokens.token_ids[column],
                "token": tokens.token_text[column],
            }
        )
    return attend, conform


def hybrid_step(
    latent,
    step,
    tokens,
    semantic,
    height,
    width,
    probe_fn,
    objective,
    conform_weight=1,
    previous=None,
    max_refinement=20,
):
    import torch

    if step > ACTIVE_LAST_STEP or not tokens.groups:
        return latent, None, previous
    if objective not in OBJECTIVES:
        raise ValueError(f"unknown attention objective {objective!r}")

    size = step_size(step)
    current = latent.detach()
    records = []
    refinements = 0
    last = None

    def evaluate(value):
        work = value.detach().requires_grad_(True)
        attention = probe_fn(work)
        attend_value, scores, attend_columns = attention_loss(
            attention, tokens.groups, height, width
        )
        embeddings, labels, conform_columns, conform_scores, _ = conform_features(
            attention, semantic, height, width
        )
        conform_value, negatives, pairs = contrastive_loss(
            embeddings, labels, previous
        )
        attend_gradient = torch.autograd.grad(
            attend_value, work, retain_graph=True
        )[0]
        conform_gradient = torch.autograd.grad(conform_value, work)[0]
        if objective == "joint":
            direction = joint_gradient(
                attend_gradient, conform_gradient, conform_weight
            )
            values = {
                "attend_weight": 1,
                "conform_weight": conform_weight,
                "attend_need": _number(attend_value),
                "conform_need": _number(conform_value),
                "gradient_cosine": gradient_cosine(
                    attend_gradient, conform_gradient
                ),
            }
        else:
            direction, values = adaptive_gradient(
                attend_gradient,
                conform_gradient,
                objective,
                attend_value,
                conform_value,
                negatives,
                step,
            )
        record = {
            "attend_loss": _number(attend_value),
            "conform_loss": _number(conform_value),
            "attend_gradient_norm": _norm(attend_gradient),
            "conform_gradient_norm": _norm(conform_gradient),
            "combined_gradient_norm": _norm(direction),
            "negative_count": negatives,
            "positive_pairs": pairs,
            **values,
            "_attend_columns": attend_columns,
            "_conform_columns": conform_columns,
            "_attend_scores": scores,
            "_conform_scores": conform_scores,
        }
        return work, direction, record

    threshold = THRESHOLDS.get(step)
    if threshold is not None:
        for _ in range(max_refinement):
            work, direction, last = evaluate(current)
            records.append(last)
            if last["attend_loss"] <= 1 - threshold:
                break
            current = (work - size * direction).detach()
            refinements += 1

    work, direction, last = evaluate(current)
    records.append(last)
    current = (work - size * direction).detach()

    with torch.no_grad():
        final_attention = probe_fn(current)
        embeddings, labels, _, _, _ = conform_features(
            final_attention, semantic, height, width
        )
    next_previous = save_previous(embeddings, labels)
    attend_dominant, conform_dominant = _dominant_metadata(
        tokens,
        semantic,
        last["_attend_columns"],
        last["_conform_columns"],
    )
    for record in records:
        record.pop("_attend_columns")
        record.pop("_conform_columns")
        record["attend_scores"] = [
            _number(value) for value in record.pop("_attend_scores").mean(0)
        ]
        record["conform_scores"] = [
            _number(value) for value in record.pop("_conform_scores")
        ]
    return current, {
        "step": step,
        "step_size": size,
        "threshold": threshold,
        "refinement_iterations": refinements,
        "previous_maps": previous is not None,
        "updates": records,
        "dominant_tokens": attend_dominant,
        "conform_tokens": conform_dominant,
    }, next_previous

"""Same-reader ablation: binary span choices from a second sampling of the image."""

from __future__ import annotations

import re
from itertools import accumulate

import torch

from .span_fusion import content_mask, decide, evidence, lattice, spans
from .view_replay import Reading, resample, well_formed_table


def atoms(task, text):
    """Never split the payload of a table cell, an OTSL tag or a TeX command."""
    if task == "table":
        return re.findall(r"<(?:[felux]cel|nl)>|[^<]+|<", text)
    if task == "formula":
        return re.findall(r"\\(?:[a-zA-Z]+|.)|[\s\S]", text)
    return list(text)


def frame(task, text):
    if task == "table":
        if not well_formed_table(text):
            return
        return re.findall(r"<(?:[felux]cel|nl)>", text)
    if task == "formula":
        # Even the names of operators and environments are fixed in this control.
        return re.findall(r"\\(?:begin|end|tag)\*?\{[^}]*\}|\\[a-zA-Z]+|\\.|[{}&$_^]", text)
    return []


def aligned_units(task, a, b, budget):
    guard = frame(task, a)
    if guard is None or frame(task, b) != guard:
        return None
    x, y = atoms(task, a), atoms(task, b)
    if max(len(x), len(y)) > 1024 or "".join(x) != a or "".join(y) != b:
        return None
    px, py = (list(accumulate(map(len, seq), initial=0)) for seq in (x, y))
    blocks = [(px[i], px[j], py[u], py[v]) for i, j, u, v in spans(x, y, budget)]
    if not blocks or any(frame(task, alt) != guard for alt in lattice(a, b, blocks)):
        return None
    return blocks


@torch.inference_mode()
def two_views(adapter, decode, image, task, cached, limit, *, scale, max_spans, margin, cap):
    base = cached["pred"]
    result = dict(triggers=0, alternate=None)

    def fallback(reason):
        return base, cached["n_tokens"], dict(result, reason=reason)

    if not base or cached["at_limit"] or cached["n_tokens"] > cap:
        return fallback("length")
    sizes = adapter.kwargs["processor_kwargs"]["images_kwargs"]["size"]
    view = resample(image, scale, True, sizes["shortest_edge"], sizes["longest_edge"])
    row = dict(task=task, sample_id="resampled")
    other_batch = adapter.prepare(view, row)
    budget = min(limit, cap + 1)
    alt, n, _ = decode(other_batch, task, budget, "baseline")
    result["alternate_tokens"] = n
    if n >= budget or not alt or "�" in alt:
        return fallback("truncated_or_empty")
    result["alternate"] = alt
    if alt == base:
        return fallback("agreement")
    blocks = aligned_units(task, base, alt, max_spans)
    if blocks is None:
        return fallback("frame")
    choices = lattice(base, alt, blocks)
    tok = adapter.tok
    ids = [tok.encode(s, add_special_tokens=False) for s in choices]
    if len(set(choices)) != len(choices) or any(
        not t or len(t) >= budget or tok.decode(t, skip_special_tokens=True) != s
        for t, s in zip(ids, choices, strict=True)
    ):
        return fallback("encoding")
    paths = [t + [tok.eos_token_id] for t in ids]
    a = Reading(adapter, adapter.prepare(image, row))
    b = Reading(adapter, other_batch)
    values = [[x + y for x, y in zip(a.score(t), b.score(t), strict=True)] for t in paths]
    result.update(
        regions=blocks,
        content=content_mask(base, alt, blocks),
        scores=[sum(x) for x in values],
        edges=evidence(ids, values, [0] * len(ids)),
    )
    winner = decide(result, margin)
    result.update(triggers=winner.bit_count(), selected=winner)
    if winner:
        return choices[winner], len(ids[winner]), result
    return fallback("margin")


def replay_controls(base, record, margin):
    """Replay fixed candidates, including the alternative alone and complete-transcript scoring."""
    texts = (
        lattice(base, record["alternate"], record["regions"]) if record.get("scores") else [base]
    )
    if texts[decide(record, margin)] != record["pred"]:
        raise ValueError("Inconsistent alternate-view replay")
    return {
        "rescaled_only": record.get("alternate") or base,
        **{
            "views_" + mode: texts[decide(record, margin, mode)]
            for mode in ("whole", "map_content", "first", "unprotected")
        },
    }

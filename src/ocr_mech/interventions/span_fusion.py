"""Resolve disjoint disagreements between two frozen readers at string boundaries.

Use only unambiguous, agreed characters as anchors. Score each admissible
combination under native tokenization, including the shared right suffix and
EOS. An individual change must win even when other disputed regions change.
"""

from __future__ import annotations

import math

import torch

from ..adapters.ctc import path_log_probs
from ..metrics.behavior import edit_grid
from .partition import eligible

DEFAULT_MARGIN = math.log(4)


def spans(a, b, budget=3):
    """Return disjoint (left_a, right_a, left_b, right_b) spans between shared anchors.

    A source character is an anchor if every optimal path consumes it by
    matching the same target character. Insertions before an anchor do not
    make its own correspondence ambiguous.
    """
    if not 1 <= budget <= 4:
        raise ValueError("A span budget of 1 to 4 is supported")
    m, n = len(a), len(b)
    f, r = edit_grid(a, b), edit_grid(a[::-1], b[::-1])
    best, gap = f[m][n], m + n + 2
    out = []
    l = t = 0
    for i in range(m):
        if any(f[i][j] + gap + r[m - i - 1][n - j] == best for j in range(n + 1)):
            continue
        matches = [
            j for j in range(n) if a[i] == b[j] and f[i][j] + r[m - i - 1][n - j - 1] == best
        ]
        if len(matches) != 1:
            continue
        j = matches[0]
        if any(
            f[i][k] + gap - 1 + r[m - i - 1][n - k - 1] == best for k in range(n) if a[i] != b[k]
        ):
            continue
        if a[l:i] != b[t:j]:
            out.append((l, i, t, j))
        l, t = i + 1, j + 1
    if a[l:] != b[t:]:
        out.append((l, m, t, n))
    while len(out) > budget:
        # Preserve the longest common anchors. Coalescing never alters a matching character.
        i = min(range(len(out) - 1), key=lambda i: out[i + 1][0] - out[i][1])
        x, y = out[i : i + 2]
        out[i : i + 2] = [(x[0], y[1], x[2], y[3])]
    return out


def lattice(a, b, spans):
    """Index each string by its bit mask of changed spans."""
    records = []
    for mask in range(1 << len(spans)):
        parts = []
        previous = 0
        for index, (l, r, s, t) in enumerate(spans):
            parts.extend([a[previous:l], b[s:t] if mask & (1 << index) else a[l:r]])
            previous = r
        records.append("".join(parts) + a[previous:])
    if records[0] != a or records[-1] != b:
        raise ValueError("Unaligned endpoints")
    return records


def content_mask(a, b, spans):
    def content(x):
        return "".join(c for c in x if c.isalnum())

    return sum(1 << i for i, (l, r, s, t) in enumerate(spans) if content(a[l:r]) != content(b[s:t]))


def score_paths(context, image, paths):
    """Batch each unique token sequence once, retaining its per-step native likelihood."""
    visual = context.visual(context.prepare([image], "text"))
    eos = context.tok.eos_token_id
    size = max(len(ids) for ids in paths)
    pad = [ids + [eos] * (size - len(ids)) for ids in paths]
    batch = context.extend(visual, pad)
    hidden = context.lm(**batch, use_cache=False).last_hidden_state
    start = visual[0].shape[1] - 1
    values = []
    for row, ids in enumerate(paths):
        target = torch.tensor(ids + [eos], device=hidden.device)
        states = hidden[row, start : start + len(target)]
        p = context.head(states).float().log_softmax(-1)
        values.append(p.gather(1, target[:, None]).flatten().tolist())
    return values


def evidence(paths, likelihoods, ctc):
    """Full scores and one-step controls, each edge directed from old to new."""
    lengths = [len(path) for path in paths]
    total = [math.fsum(x) for x in likelihoods]
    out = []
    for i in range(len(paths).bit_length() - 1):
        edges = []
        for a in range(len(paths)):
            b = a | (1 << i)
            if a == b:
                continue
            pivot = next(
                (j for j, (x, y) in enumerate(zip(paths[a], paths[b], strict=False)) if x != y),
                min(lengths[a], lengths[b]),
            )
            # A shorter complete path contributes its EOS at the pivot.
            first = likelihoods[b][pivot] - likelihoods[a][pivot]
            edges.append(dict(a=a, b=b, ctc=ctc[b] - ctc[a], lm=total[b] - total[a], first=first))
        out.append(edges)
    return out


def decide(record, margin, mode="robust"):
    """All comparisons use one candidate set. Return the accepted mask, zero for fallback."""
    if not record.get("scores"):
        return 0
    scores = record["scores"]
    end = len(scores) - 1
    allowed = record["content"]
    if mode in {"whole", "whole_content"}:
        if mode == "whole_content" and allowed != end:
            return 0
        return end if scores[end] - scores[0] > margin else 0
    if mode in {"map", "map_content"}:
        candidates = (
            range(len(scores))
            if mode == "map"
            else [m for m in range(len(scores)) if m & allowed == m]
        )
        return max(candidates, key=lambda m: scores[m] - m.bit_count() * margin)
    if mode not in {"original", "reverse", "robust", "first", "ctc", "vlm", "unprotected"}:
        raise ValueError(mode)
    accepted = 0
    for i, edges in enumerate(record["edges"]):
        bit = 1 << i
        if not bit & allowed and mode != "unprotected":
            continue
        gains = []
        for edge in edges:
            if mode == "original" and edge["a"] != 0:
                continue
            if mode == "reverse" and edge["b"] != end:
                continue
            if mode == "ctc":
                gain = edge["ctc"]
            elif mode == "vlm":
                gain = edge["lm"]
            else:
                gain = edge["ctc"] + edge["first" if mode == "first" else "lm"]
            gains.append(gain)
        if min(gains) > margin:
            accepted |= bit
    return accepted


@torch.inference_mode()
def fuse(
    context, ctc, image, cached, limit, *, max_spans=3, margin=DEFAULT_MARGIN, observation=None
):
    base = cached["pred"]
    result = dict(triggers=0, line_read=None)

    def fallback(reason):
        return base, cached["n_tokens"], dict(result, reason=reason)

    if cached["at_limit"] or not eligible(image, base):
        return fallback("domain")
    reading, prob = ctc.read(image) if observation is None else observation
    result["line_read"] = reading
    if not reading or reading == base:
        return fallback("agreement")
    if len(reading) > 2 * 72 or "�" in reading:
        return fallback("length")
    regions = spans(base, reading, max_spans)
    variants = lattice(base, reading, regions)
    result.update(regions=regions, content=content_mask(base, reading, regions))
    if len(set(variants)) != len(variants):
        return fallback("ambiguous")
    scores = path_log_probs(prob, ctc.alphabet, variants)
    if any(x is None for x in scores.values()):
        return fallback("ctc")
    paths = [context.encode(s) for s in variants]
    if any(
        not ids or len(ids) >= limit or context.tok.decode(ids, skip_special_tokens=True) != s
        for s, ids in zip(variants, paths, strict=True)
    ):
        return fallback("encoding")
    lm = score_paths(context, image, paths)
    c = [scores[s] for s in variants]
    joint = [math.fsum(value) + v for value, v in zip(lm, c, strict=True)]
    if not all(map(math.isfinite, joint)):
        return fallback("nonfinite")
    result.update(scores=joint, edges=evidence(paths, lm, c), lengths=[len(p) for p in paths])
    selected = decide(result, margin)
    result.update(selected=selected, triggers=selected.bit_count())
    if not selected:
        return fallback("margin")
    return variants[selected], len(paths[selected]), result

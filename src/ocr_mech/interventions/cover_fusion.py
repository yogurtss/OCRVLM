"""Resolve an edit after covering it and the first shared character on the right.

The comparison fixes the native common token prefix. It sums first covers of
each *visible* prefix. When either side cannot be enumerated within the cap,
both sides of this comparison fall back to their complete native likelihood.
The matched control takes just the native token path to the same character.
"""

from __future__ import annotations

import math
from collections import defaultdict

import torch

from .prefix_mass import SurfaceIndex, common_length, event, likelihoods
from .span_fusion import lattice


def native_cover(req, ids):
    """Restrict the event to its native path without clipping any covering token."""
    if req is None:
        return None
    prefix, terms = req
    if tuple(ids[: len(prefix)]) != prefix:
        raise ValueError("Path does not extend the fixed prefix")
    suffix = ids[len(prefix) :]
    for history, last in terms:
        j = len(history)
        if j < len(suffix) and tuple(suffix[:j]) == history and suffix[j] in last:
            return prefix, [(history, (suffix[j],))]
    return None


def prepare(index, paths, texts, record, budget):
    requests = {}
    details = []
    spans = record["regions"]
    for i, edges in enumerate(record["edges"]):
        if not record["content"] & (1 << i):
            continue
        l, r, s, t = spans[i]
        for e in edges:
            a, b = e["a"], e["b"]
            # Earlier spans may have changed the character offset in this context.
            offset = l + sum(
                v - u - (y - x) for j, (x, y, u, v) in enumerate(spans[:i]) if a & (1 << j)
            )
            first = common_length(texts[a], texts[b]) + 1
            prefix = tuple(paths[a][: common_length(paths[a], paths[b])])
            n = len(details)
            details.append(dict(position=i, a=a, b=b, ctc=e["ctc"], full=e["lm"]))
            both = {}
            for k, width in [(a, r - l), (b, t - s)]:
                end = max(first, offset + width + 1)
                req = event(index, prefix, texts[k], end, budget)
                native = native_cover(req, [*paths[k], index.eos])
                if native is None:
                    break
                both[n, "sum", k] = req
                both[n, "native", k] = native
            if len(both) == 4:
                requests.update(both)
    return details, requests


def choose(details, values, margin):
    """The same fallback, coverage, CTC, margins and contexts for both controls."""
    masks = {}
    for key in ("sum", "native"):
        tests = defaultdict(list)
        for n, d in enumerate(details):
            left, right = (n, key, d["a"]), (n, key, d["b"])
            if (left in values) != (right in values):
                raise ValueError("Only one endpoint scored")
            if left in values:
                d[key] = values[right] - values[left]
            tests[d["position"]].append(d["ctc"] + d.get(key, d["full"]))
        masks[key] = sum(1 << i for i, gains in tests.items() if min(gains) > margin)
    return masks


@torch.inference_mode()
def refine(context, image, cached, record, margin, budget):
    if budget < 1:
        raise ValueError("A positive history budget is required")
    base = cached["pred"]
    if not record.get("scores") or not record["content"]:
        return base, cached["n_tokens"], record
    if getattr(context, "surface_index", None) is None:
        context.surface_index = SurfaceIndex(context.tok)
    texts = lattice(base, record["line_read"], record["regions"])
    paths = [context.encode(s) for s in texts]
    edges, reqs = prepare(context.surface_index, paths, texts, record, budget)
    values = {}
    if reqs:
        vectors = likelihoods(context, context.visual(context.prepare([image], "text")), reqs)
        values = dict(
            zip(vectors, torch.stack(list(vectors.values())).flatten().tolist(), strict=True)
        )
        if not all(math.isfinite(x) for x in values.values()):
            return base, cached["n_tokens"], dict(triggers=0, reason="nonfinite_cover")
    masks = choose(edges, values, margin)
    selected = masks["sum"]
    info = dict(
        record,
        full_selection=record["selected"],
        native_cover=masks["native"],
        cover_edges=edges,
        selected=selected,
        triggers=selected.bit_count(),
    )
    if selected:
        info.pop("reason", None)
    else:
        info["reason"] = "margin"
    return texts[selected], len(paths[selected]) if selected else cached["n_tokens"], info

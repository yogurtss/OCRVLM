"""Recheck only selected character edits under integer shifts of one CTC input."""

from __future__ import annotations

import math
from collections import defaultdict

import torch

from ..adapters.ctc import path_log_probs
from .span_fusion import lattice

RULES = ("shift_mean", "shift_all", "shift_center", "half_ctc", "double_margin")


def candidates(base, primary, final):
    """Geometry and field changes must never be reversible by this probe."""
    if (
        final == base
        or primary["pred"] != final
        or primary.get("route") != "spans"
        or not primary.get("cover_edges")
        or not primary.get("selected")
    ):
        return None
    texts = lattice(primary.get("compacted", base), primary["line_read"], primary["regions"])
    if texts[primary["selected"]] != final:
        raise ValueError("Unreproducible input to CTC stability check")
    return texts


def translated(tensor):
    """Five identical canvases. Only the integer offset varies."""
    n, c, h, w = tensor.shape
    if n != 1 or h != 48 or w < 1:
        raise ValueError("Expected one PP-OCRv6 line")
    color = torch.cat([tensor[..., 0, :], tensor[..., -1, :]], -1).median(-1).values
    views = color[..., None, None].expand(5, c, h, w + 4).clone()
    for i in range(5):
        views[i, :, :, i : i + w] = tensor[0]
    return views


@torch.inference_mode()
def observe(reader, image, texts):
    tensor = reader.processor(image.convert("RGB"), return_tensors="pt")["pixel_values"]
    views = translated(tensor.to(reader.device))
    prob = reader.model(pixel_values=views).last_hidden_state
    values = [path_log_probs(row, reader.alphabet, texts) for row in prob]
    return [[p[s] for s in texts] for p in values]


def evidence(primary, values, margin):
    """Return one decision per chosen bit. Compare the same endpoints for every offset."""
    count = 1 << len(primary["regions"])
    if len(values) != 5 or any(len(row) != count for row in values):
        raise ValueError("Incomplete CTC controls")
    if any(v is None or not math.isfinite(v) for row in values for v in row):
        return {}
    selected = primary["selected"]
    groups = defaultdict(list)
    for edge in primary["cover_edges"]:
        j = edge["position"]
        if not selected & (1 << j):
            continue
        a, b = edge["a"], edge["b"]
        if a & (1 << j) or a | (1 << j) != b or not 0 <= a < b < count:
            raise ValueError("Invalid CTC context")
        lm, ctc = edge.get("sum", edge["full"]), edge["ctc"]
        if not math.isfinite(lm + ctc) or lm + ctc <= margin:
            raise ValueError("Original edit was not accepted")
        gains = [lm + (row[b] - row[a]) for row in values]
        groups[j].append(
            dict(
                a=a,
                original=lm + ctc,
                shift_mean=math.fsum(gains) / len(gains),
                shift_all=min(gains),
                shift_center=gains[2],
                half_ctc=lm + 0.5 * ctc,
                double_margin=lm + ctc - margin,
            )
        )
    if sum(1 << j for j in groups) != selected:
        raise ValueError("Missing selected bit")
    result = {}
    for j, edges in groups.items():
        if len({edge["a"] for edge in edges}) != count // 2 or len(edges) != count // 2:
            raise ValueError("Missing comparison contexts")
        result[j] = {name: min(e[name] for e in edges) for name in ("original", *RULES)}
    return result


def revert(texts, primary, blocked):
    mask = primary["selected"]
    for j in blocked:
        if not mask & (1 << j):
            raise ValueError("Only selected edits can be reverted")
        mask ^= 1 << j
    return texts[mask]


def stable_read(reader, image, base, primary, final, margin):
    """One-sample decision. No reference, data source, batch statistics or image ID."""
    texts = candidates(base, primary, final)
    if not texts:
        return final
    effects = evidence(primary, observe(reader, image, texts), margin)
    return revert(texts, primary, [j for j, e in effects.items() if e["shift_mean"] <= margin])

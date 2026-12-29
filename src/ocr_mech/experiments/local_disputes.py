"""Development control. Keep proposals fixed but score each dispute on short crops."""

from __future__ import annotations

import math
from statistics import median

import torch

from ..interventions.line_evidence import align_frames
from ..interventions.span_fusion import lattice, score_paths

RADII = (1, 2, 4)


def proposals(base, row):
    """Only content spans with complete scores. The model sees neither targets nor boxes."""
    if not row.get("scores"):
        return
    start = row.get("compacted", base)
    for j, (x, y, a, b) in enumerate(row["regions"]):
        if row["content"] & (1 << j):
            yield j, (a, b, start[x:y])


def recrop(image, centers, other, region, radius):
    a, b, original = region
    if len(centers) != len(other) or not 0 <= a <= b <= len(other):
        raise ValueError("Recognition and CTC alignment differ")
    cuts = [0] + [
        round((x + y) * image.width / 2) for x, y in zip(centers, centers[1:], strict=False)
    ] + [image.width]
    start, end = max(0, a - radius), min(len(other), b + radius)
    box = (cuts[start], 0, cuts[end], image.height)
    old = other[start:a] + original + other[b:end]
    return box, old, other[start:end]


@torch.inference_mode()
def views(ctx, reader, image, row, queries):
    other, prob = reader.read(image)
    if row["line_read"] != other:
        raise ValueError("Auxiliary changed")
    w = reader.processor.get_target_size([(image.height, image.width)]).width
    centers = align_frames(prob, min(1.0, w / reader.processor.pad_size["width"]))
    for j, q in queries:
        record = []
        for radius in RADII:
            box, x, y = recrop(image, centers, other, q, radius)
            paths = [ctx.encode(v) for v in (x, y)]
            valid = all(
                ids and len(ids) <= 128 and ctx.tok.decode(ids, skip_special_tokens=True) == text
                for ids, text in zip(paths, (x, y), strict=True)
            )
            scores = None
            if valid:
                scores = [math.fsum(z) for z in score_paths(ctx, image.crop(box), paths)]
            record.append(dict(box=box, p=scores))
        yield j, record


def replay(base, row, records, margin=math.log(4)):
    """Compare substitution, addition and averaging with the same full-context control."""
    masks = {k: row.get("selected", 0) for k in ("scope_lines", "local", "plus", "average")}
    if not records:
        return dict.fromkeys(masks, row["pred"])
    texts = lattice(row.get("compacted", base), row["line_read"], row["regions"])
    if texts[masks["scope_lines"]] != row["pred"]:
        raise ValueError("Invalid source selection")
    if {j for j, _ in proposals(base, row)} != records.keys():
        raise ValueError("Missing local candidates")
    for j, views_at_j in records.items():
        if len(views_at_j) != len(RADII):
            raise ValueError("Incomplete local controls")
        scores = [r["p"] for r in views_at_j]
        diff = median(0.0 if p is None else p[1] - p[0] for p in scores)
        edges = [e for e in row["cover_edges"] if e["position"] == j]
        ctc = min(e["ctc"] for e in edges)
        original = min(e.get("sum", e["full"]) for e in edges)
        joint = min(e.get("sum", e["full"]) + e["ctc"] for e in edges)
        for name, gain in {
            "local": ctc + diff,
            "plus": joint + diff,
            "average": ctc + 0.5 * (original + diff),
        }.items():
            if not math.isfinite(gain):
                raise ValueError("Nonfinite crop likelihood")
            masks[name] = (masks[name] & ~(1 << j)) | (int(gain > margin) << j)
    return {name: texts[index] for name, index in masks.items()}

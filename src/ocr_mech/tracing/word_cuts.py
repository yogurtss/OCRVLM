"""Score the same string through two segmentations by swapping just the break location."""

from __future__ import annotations

import torch

from ..interventions.word_check import path_scores


def encode(ctx, word, cuts):
    out = {"literal": ctx.encode(word)}
    for i, cut in enumerate(cuts):
        head, tail = word[:cut], word[cut:]
        out[f"cut{i}"] = ctx.encode(head) + ctx.encode(tail)
        out[f"space{i}"] = ctx.encode(head + " " + tail)
    for key, ids in out.items():
        expected = word
        if key.startswith("space"):
            cut = cuts[int(key[-1])]
            expected = word[:cut] + " " + word[cut:]
        if not ids or ctx.tok.decode(ids, skip_special_tokens=True) != expected:
            raise ValueError("Invalid text path")
    return out


@torch.inference_mode()
def measure(ctx, images, words, cuts):
    if len(images) != 6 or len(words) != 2 or len(cuts) != 2:
        raise ValueError("Expected two spellings, each with three placements")
    inputs = ctx.prepare(images, "text")
    grid = inputs["image_grid_thw"]
    if not torch.equal(grid, grid[:1].expand_as(grid)):
        raise ValueError("Grid size changed")
    free = list(ctx.greedy(inputs, limit=48))
    visual = ctx.visual(inputs)
    encodings = [encode(ctx, word, cuts) for word in words]
    scores = {}
    for name in encodings[0]:
        paths = [e[name] for e in encodings]
        a, b = path_scores(ctx, visual, paths)
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise ValueError("Nonfinite path likelihood")
        first = next((i for i, (x, y) in enumerate(zip(*paths)) if x != y), min(map(len, paths)))
        scores[name] = dict(
            totals=[a.sum(-1).tolist(), b.sum(-1).tolist()],
            first=(b[:, first] - a[:, first]).tolist(),
            common=float((a[:, :first] - b[:, :first]).abs().max()) if first else 0.0,
        )
    return dict(paths=encodings, scores=scores, grid=grid[0].tolist(), free=free)

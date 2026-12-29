"""Cross spatial gaps and path boundaries on matched word pairs."""

from __future__ import annotations

import torch

from ..data.word_spacing import TARGETS, VIEWS, strings
from ..interventions.word_check import path_scores


def encode(ctx, text, split, left):
    paths = {}
    for key, value in strings(text, split, left).items():
        ids = (
            ctx.encode(text[:split]) + ctx.encode(text[split:])
            if key == "boundary"
            else ctx.encode(value)
        )
        if not ids or ctx.tok.decode(ids, skip_special_tokens=True) != value:
            raise ValueError("Non-roundtripping lexical encoding")
        paths[key] = ids
    return paths


def score(ctx, visual, paths):
    a, b = paths
    shared = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(map(len, paths)))
    reg, changed = path_scores(ctx, visual, paths)
    if not torch.isfinite(reg).all() or not torch.isfinite(changed).all():
        raise ValueError("Nonfinite word score")
    return dict(
        shared=shared,
        length=[len(a), len(b)],
        first=(changed[:, shared] - reg[:, shared]).tolist(),
        total=(changed[:, shared:].sum(-1) - reg[:, shared:].sum(-1)).tolist(),
        max_common=float((reg[:, :shared] - changed[:, :shared]).abs().max()) if shared else 0,
    )


@torch.inference_mode()
def probe(ctx, changed, regular, inputs, info):
    panels = [inputs[condition, view] for condition in TARGETS for view in VIEWS]
    batch = ctx.prepare(panels, "text")
    grid = batch["image_grid_thw"]
    if not torch.equal(grid, grid[:1].expand_as(grid)):
        raise ValueError("Token grid mismatch")
    free = list(ctx.greedy(batch, limit=48))
    if len(free) != len(panels):
        raise ValueError("Missing free generation")
    visual = ctx.visual(batch)
    old, new = [encode(ctx, s, info["split"], info["left"]) for s in (regular, changed)]
    scores = {key: score(ctx, visual, [old[key], new[key]]) for key in old}
    return dict(info=info, grid=grid[0].tolist(), free=free, scores=scores, old=old, new=new)

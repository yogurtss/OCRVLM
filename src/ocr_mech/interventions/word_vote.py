"""Vote once per reading that breaks the original word. Abstentions retain the raw OCR."""

from __future__ import annotations

from collections import Counter
import torch

from .word_views import word_views, proposals, options, one_edit

SEPARATED = ("gap", "parts", "reverse", "spaced")


def decide(readings):
    """Only separated spellings count. Independent halves form a single proposal."""
    candidates = proposals(readings)
    old = candidates["raw"]
    baseline = options(candidates)
    votes = Counter(candidates[k] for k in SEPARATED if k in candidates)
    top = votes.most_common()
    winner = None
    if top and top[0][1] >= 2 and (len(top) == 1 or top[0][1] > top[1][1]):
        winner = top[0][0]
    gap = candidates.get("gap")
    parts = candidates.get("parts")
    jointly = gap if gap and parts == gap else None
    return dict(
        **baseline,
        separated=winner or old,
        double=jointly or old,
        separated_letter=winner if winner and one_edit(old, winner) is not None else old,
        separated_backoff=winner or baseline["majority"],
        double_backoff=jointly or baseline["majority"],
        parts_backoff=winner or parts or gap or old,
        length_gap=gap if gap and (len(gap) == len(old) or parts == gap) else old,
    )


@torch.inference_mode()
def transcribe(ctx, image, limit=48):
    """The original and the five transformations needed for the separated vote only."""
    raw = next(ctx.greedy(ctx.prepare([image], "text"), limit=limit))
    panels, _ = word_views(image)
    del panels["padded"]
    batch = ctx.prepare(list(panels.values()), "text")
    grid = batch["image_grid_thw"]
    if not torch.equal(grid, grid[:1].expand_as(grid)):
        raise ValueError("Different grids")
    observations = dict(zip(panels, ctx.greedy(batch, limit=limit), strict=True))
    # The vote excludes padding. Supply a deliberately invalid control to proposals().
    observations.update(raw=raw, padded=dict(pred="", truncated=True))
    return decide(observations)["separated"]

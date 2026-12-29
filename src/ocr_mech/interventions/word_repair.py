"""Conservative case-preserving corrections for a caller-supplied word crop."""

from __future__ import annotations

import torch

from .word_views import one_edit, word_views
from .word_vote import decide


def same_case(old: str, new: str) -> bool:
    i = one_edit(old, new)
    return i is not None and old[i].isupper() == new[i].isupper()


def choices(observations):
    """Report simpler alternatives alongside the primary conservative repair."""
    reads = dict(observations, padded=dict(pred="", truncated=True))
    alternatives = decide(reads)
    old, gap, vote = (alternatives[key] for key in ("raw", "gap", "separated"))
    eligible = not reads["raw"]["truncated"] and "�" not in old
    case = eligible and same_case(old, vote)
    gap_case = eligible and same_case(old, gap)
    return dict(
        raw=old,
        gap=gap,
        separated=vote,
        separated_letter=alternatives["separated_letter"],
        # The raw reading is included once and there is no outer-padding view.
        all_five=alternatives["majority"],
        case_vote=vote if case else old,
        case_gap=gap if gap_case else old,
        case_halves=gap if gap_case and gap == alternatives["parts"] else old,
        confirmed=vote if case and gap == vote else old,
    )


@torch.inference_mode()
def observe(context, image, *, limit=48):
    """Collect one raw and five transformed readings with no auxiliary recognizer."""
    raw = next(context.greedy(context.prepare([image], "text"), limit=limit))
    panels, _ = word_views(image)
    del panels["padded"]
    batch = context.prepare(list(panels.values()), "text")
    grid = batch["image_grid_thw"]
    if not torch.equal(grid, grid[:1].expand_as(grid)):
        raise ValueError("Expected identical prepared image sizes")
    return dict(raw=raw, **dict(zip(panels, context.greedy(batch, limit=limit), strict=True)))


def transcribe(context, image, *, limit=48):
    return choices(observe(context, image, limit=limit))["confirmed"]

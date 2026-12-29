"""Conservative support checks for an already specified English word box."""

from __future__ import annotations

import torch

from . import word_length, word_repair, word_views, word_vote
from .word_views import compact

SINGLE = ("support_three", "support_four")
HYBRID = ("single_ctc", "gap_ctc", "equal_ctc", "support_ctc")


def proposed(raw, auxiliary, *, equal=False):
    """Restrict the second reader to the same letter changes as the base checks."""
    base = compact(raw["pred"])
    if raw["truncated"] or "�" in base:
        return False
    if word_repair.same_case(base, auxiliary):
        return True
    return bool(
        not equal and base.isascii() and base.isalpha()
        and word_length.inserted_letter(base, auxiliary) is not None
    )


def choices(readings, auxiliary=None):
    """Apply checks on effective votes. Left and right form one observation."""
    options = word_length.choices(readings)
    current, candidate = options["raw"], options["confirmed_insert"]
    parsed = word_views.proposals(dict(readings, padded=dict(pred="", truncated=True)))
    votes = sum(parsed.get(k) == candidate for k in word_vote.SEPARATED)
    options.update(
        support_three=candidate if votes >= 3 else current,
        support_four=candidate if votes == 4 else current,
    )
    if auxiliary is not None:
        extra = compact(auxiliary)
        ok = proposed(readings["raw"], extra)
        options.update(
            pp6=extra,
            single_ctc=extra if ok else current,
            gap_ctc=extra if ok and extra == options["gap"] else current,
            equal_ctc=extra if ok and extra == options["confirmed"] else current,
            support_ctc=extra if ok and extra == candidate else current,
        )
    return options


def needs_views(method, raw, auxiliary):
    """Determine the workload before rendering any additional image."""
    if method in SINGLE:
        return True
    if method not in HYBRID:
        raise ValueError(f"Not a support check: {method}")
    return method != "single_ctc" and proposed(
        raw, compact(auxiliary), equal=method == "equal_ctc"
    )


@torch.inference_mode()
def transcribe(context, image, reader, method, *, limit=48):
    if method not in HYBRID:
        raise ValueError("This path requires a word-level PP6 check")
    raw = next(context.greedy(context.prepare([image], "text"), limit=limit))
    old = compact(raw["pred"])
    auxiliary = compact(reader.read(image)[0])
    use_views = needs_views(method, raw, auxiliary)
    if use_views:
        # Keep the same five panels, batch order and greedy budget as word_repair.observe.
        panels, _ = word_views.word_views(image)
        del panels["padded"]
        batch = context.prepare(list(panels.values()), "text")
        grid = batch["image_grid_thw"]
        if not torch.equal(grid, grid[:1].expand_as(grid)):
            raise ValueError("Expected a shared word grid")
        reads = dict(raw=raw, **dict(zip(panels, context.greedy(batch, limit=limit), strict=True)))
        pred = choices(reads, auxiliary)[method]
    elif method == "single_ctc" and proposed(raw, auxiliary):
        pred = auxiliary
    else:
        pred = old
    return dict(
        pred=pred, original=old, original_at_limit=raw["truncated"],
        auxiliary=auxiliary, transformed_views=5 if use_views else 0,
    )

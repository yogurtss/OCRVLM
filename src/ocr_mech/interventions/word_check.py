"""Matched local deletions for a single-letter dispute, with exact EOS marginalization."""

from __future__ import annotations

import math

import numpy as np
import torch
from PIL import Image, ImageDraw

from .word_views import ink_and_background, one_edit, slot


def letter_box(image, n, index):
    """Estimate a slot from text length, then snap to two low-crossing gaps."""
    if not 0 <= index < n:
        raise ValueError("Invalid letter index")
    ink, color = ink_and_background(image)
    w, h = image.size
    mass = ink.sum(0)
    support = np.flatnonzero(mass > mass.max() * 0.02)
    left, right = (int(support[0]), int(support[-1]) + 1) if len(support) > 1 else (0, w)
    width = (right - left) / n
    a = slot(ink, left + index * width, 0.43 * width) if index else 0
    b = slot(ink, left + (index + 1) * width, 0.43 * width) if index + 1 < n else w
    if b <= a:
        a = int(np.clip(round(left + index * width), 0, w - 1))
        b = min(w, a + max(1, round(width)))
    return (a, 0, b, h), color


def occlusions(image, rect, color):
    """Remove the indicated footprint, or the same area at the opposite end."""
    w, h = image.size
    a, t, b, d = rect
    if not (0 <= a < b <= w and 0 <= t < d <= h):
        raise ValueError("Deletion outside the image")
    span = b - a
    x = w - span if a + b <= w else 0
    if max(a, x) < min(b, x + span):
        return None

    def erase(start, stop):
        im = image.convert("RGB").copy()
        ImageDraw.Draw(im).rectangle((start, t, stop - 1, d - 1), fill=color)
        return im

    return [
        image.convert("RGB"),
        erase(a, b),
        erase(x, x + span),
        Image.new("RGB", image.size, color),
    ]


def path_scores(ctx, visual, paths):
    """Score both paths in one batch. Future suffix padding is ignored by causal attention."""
    if len(paths) != 2 or any(not ids for ids in paths):
        raise ValueError("Need two nonempty paths")
    size = max(map(len, paths))
    padded = [list(ids) + [min(ctx.eos)] * (size - len(ids)) for ids in paths]
    inp = ctx.extend(visual, padded)
    state = ctx.lm(**inp, use_cache=False).last_hidden_state[:, -size - 1 :]
    result = []
    for ids, h in zip(paths, state.chunk(2), strict=True):
        logp = ctx.head(h).float().log_softmax(-1)
        labels = torch.tensor(ids, device=logp.device).expand(len(logp), -1)
        path = logp[:, : len(ids)].gather(2, labels[..., None]).squeeze(2)
        end = logp[:, len(ids), sorted(ctx.eos)].logsumexp(-1)
        result.append(torch.cat([path, end[:, None]], dim=1))
    return result


@torch.inference_mode()
def contrast(ctx, image, before, after, *, rect=None):
    """Compare two *proposed* strings. Only the labelled mechanism test passes a box."""
    index = one_edit(before, after)
    if index is None:
        return dict(reason="not_one_letter")
    estimated, color = letter_box(image, len(before), index)
    box = estimated if rect is None else rect
    views = occlusions(image, box, color)
    if not views:
        return dict(reason="overlap")
    paths = [ctx.encode(s) for s in (before, after)]
    for text, ids in zip((before, after), paths, strict=True):
        if not ids or len(ids) > 48 or ctx.tok.decode(ids, skip_special_tokens=True) != text:
            return dict(reason="encoding")
    first = next((j for j, (a, b) in enumerate(zip(*paths)) if a != b), min(map(len, paths)))
    batch = ctx.prepare(views, "text")
    grid = batch["image_grid_thw"]
    if not torch.equal(grid, grid[:1].expand_as(grid)):
        raise ValueError("Changed grid under local mask")
    visual = ctx.visual(batch)
    scores = path_scores(ctx, visual, paths)
    if not all(torch.isfinite(s).all() for s in scores):
        raise ValueError("Nonfinite likelihood")
    a, b = scores
    common = float((a[:, :first] - b[:, :first]).abs().max()) if first else 0.0
    difference = b[:, first:].sum(-1) - a[:, first:].sum(-1)
    step = b[:, first] - a[:, first]
    return dict(
        scores=difference.tolist(),
        first=step.tolist(),
        common=common,
        tokens=list(map(len, paths)),
        index=index,
        shared=first,
        rect=list(box),
        annotated=rect is not None,
        grid=grid[0].tolist(),
    )


def decisions(scores, margin=math.log(4)):
    """Positive means change the raw transcription. All scores are natural log units."""
    orig, near, far, blank = scores
    if not all(math.isfinite(x) for x in scores):
        raise ValueError("Need finite score differences")
    return dict(
        direct=orig > 0,
        local=orig - near > margin,
        remote=orig - far > margin,
        blank=orig - blank > margin,
        localized=orig - near > margin and far - near > margin,
        weighted=orig - 0.5 * near > margin and far > near,
    )

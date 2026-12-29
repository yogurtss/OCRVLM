"""Hold four generated glyphs fixed and vary the three earlier separators."""

from __future__ import annotations

import torch

from .stop_probe import stop_odds


def paths(ctx, text):
    """Encode one character at a time, so only separator tokens change."""
    symbols = {k: ctx.encode(k) for k in ("|", " |", "｜", "·")}
    if any(len(v) != 1 or ctx.tok.decode(v) != k for k, v in symbols.items()):
        raise ValueError("Need single-token vertical marks and matched dot")
    parts = [ctx.encode(c) for c in text[:4]]
    if len(parts) != 4 or not all(parts):
        raise ValueError("Expected four initial Han characters")
    cases = {}
    for name, sep in (("clean", ""), ("bars", "|"), ("dots", "·")):
        ids = []
        for i, group in enumerate(parts):
            if i and sep:
                ids += symbols[sep]
            ids += group
        if ctx.tok.decode(ids) != sep.join(text[:4]):
            raise ValueError("Inexact glyph history")
        cases[name] = ids
    return cases, len(parts[0]), [symbols[k][0] for k in ("|", " |", "｜")]


def odds(ctx, visual, text):
    cases, first, marked = paths(ctx, text)
    stored = {}
    initial = []
    for name, ids in cases.items():
        inp = ctx.extend(visual, [ids])
        hidden = ctx.lm(**inp, use_cache=False).last_hidden_state
        places = [-len(ids) - 1, first - len(ids) - 1, -1]
        scores = stop_odds(ctx.head(hidden[:, places]), marked)
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite separator odds")
        initial.append(scores[:, :2])
        stored[name] = scores[:, 2].tolist()
    base, bars, dots = initial
    stored.update(start=base[:, 0].tolist(), first=base[:, 1].tolist())
    return dict(
        odds=stored, paths=cases, mark_ids=marked,
        shared_max=float((bars - dots).abs().max()),
        length_max=float((base - dots).abs().max()),
    )


@torch.inference_mode()
def observe(ctx, views, text=None):
    batch = ctx.prepare(list(views.values()), "text")
    grid = batch["image_grid_thw"]
    if not torch.equal(grid, grid[:1].expand_as(grid)):
        raise ValueError("Processor grid changed between views")
    free = dict(zip(views, ctx.greedy(batch, limit=64), strict=True))
    result = dict(grid=grid[0].tolist(), free=free, order=list(views))
    if text:
        result.update(odds(ctx, ctx.visual(batch), text))
    return result

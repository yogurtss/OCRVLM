"""Which representation carries the effect of a yet-unread continuation?"""

from __future__ import annotations

from copy import deepcopy
import math

import torch

from ..data.future_context import STATES, CONTEXTS, SIZE
from ..interventions.word_check import path_scores
from .stop_probe import visual_rows
from .stop_routes import exchange, last_logits, prefix_cache, recurrent


def spellings(ctx, case):
    """Canonical prefixes stop before either continuation. Never include a candidate ending."""
    strings = case.targets
    paths = [ctx.encode(x) for x in strings]
    for t, ids in zip(strings, paths, strict=True):
        if not ids or ctx.tok.decode(ids, skip_special_tokens=True) != t:
            raise ValueError("Path does not reproduce target")
    shared = next((i for i, (x, y) in enumerate(zip(*paths)) if x != y), None)
    if shared is None:
        raise ValueError("Word must branch within both spellings")
    native = [
        ctx.encode(case.sentence(i, j))[: len(paths[i])] == paths[i]
        for i in range(2)
        for j in range(2)
    ]
    return paths, shared, native


def partition(grid, cut, length):
    """The early group ends at least one merged column before the changed suffix."""
    columns = grid.shape[1]
    early = math.floor(columns * cut / SIZE[0]) - 1
    if not 1 <= early < columns:
        raise ValueError("Insufficient separation before suffix")
    groups = grid.new_full((length,), 4)
    groups[grid[:, :early].flatten()] = 1
    groups[grid[:, early:].flatten()] = 2
    return groups, early


def query(ctx, visual, ids):
    if ids:
        return ctx.extend(visual, [ids])
    emb, pos = visual
    return dict(inputs_embeds=emb, position_ids=pos, attention_mask=pos.new_ones(emb.shape[:2]))


def mixed_visual(emb, pos, sites):
    """Prepare all four pairs of early/late sites at the input to the first decoder block."""
    if len(emb) != 2 or not torch.equal(emb[0, sites == 4], emb[1, sites == 4]):
        raise ValueError("The two continuations must use the same template")
    masks = (torch.arange(4, device=emb.device)[:, None] & sites[None]) != 0
    mixed = torch.where(masks[..., None], emb[:1], emb[1:2])
    if not torch.equal(mixed[0], emb[1]) or not torch.equal(mixed[-1], emb[0]):
        raise ValueError("Input exchange changed an endpoint")
    return mixed, pos[:, :1].expand(-1, 4, -1).contiguous()


def cache_contrast(ctx, emb, pos, sites, ids, tokens):
    """Exchange the two spatial groups, text rows and any Ovis aggregated state."""
    a, b = [query(ctx, (emb[i : i + 1], pos[:, :1]), ids) for i in range(2)]
    if not torch.equal(a["inputs_embeds"][:, -1], b["inputs_embeds"][:, -1]):
        raise ValueError("The last query changed")
    size = a["inputs_embeds"].shape[1] - 1
    groups = sites.new_full((size,), 4)
    if len(sites) > size and int(sites[-1]) != 4:
        raise ValueError("Decision query cannot be part of the image")
    groups[: len(sites)] = sites[:size]
    ca, cb = prefix_cache(ctx, a), prefix_cache(ctx, b)
    first = last_logits(ctx, a, deepcopy(ca))
    second = last_logits(ctx, b, deepcopy(cb))
    limit = 16 if any(map(recurrent, ca.layers)) else 8
    logits = torch.stack([last_logits(ctx, a, exchange(ca, cb, groups, i)) for i in range(limit)])
    identity = float(
        torch.maximum((logits[0] - second).abs().max(), (logits[-1] - first).abs().max())
    )
    if not torch.isfinite(logits).all() or identity > 0.04:
        raise ValueError("Self-patching or full cache replacement failed")
    return dict(
        odds=(logits[:, tokens[0]] - logits[:, tokens[1]]).tolist(),
        identity=identity,
        n=[int((groups == bit).sum()) for bit in (1, 2, 4)],
    )


def margins(ctx, visual, paths, shared):
    """A minus B until the target has been written. Exclude the terminal event and suffix."""
    a, b = path_scores(ctx, visual, paths)
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("Invalid target likelihood")
    return dict(
        first=(a[:, shared] - b[:, shared]).tolist(),
        word=(a[:, shared:-1].sum(-1) - b[:, shared:-1].sum(-1)).tolist(),
        shared_max=float((a[:, :shared] - b[:, :shared]).abs().max()) if shared else 0.0,
    )


@torch.inference_mode()
def evaluate(ctx, case, images, geometry):
    """Paired free OCR and controlled word likelihood. Paths are for diagnosis only."""
    paths, shared, native = spellings(ctx, case)
    odds, free, routes = {}, {}, {}
    grid_seen = None
    for state in STATES:
        batch = ctx.prepare([images[state, k] for k in CONTEXTS], "text")
        emb, pos = ctx.visual(batch)
        grid = visual_rows(
            batch,
            ctx.model.config.image_token_id,
            ctx.proc.image_processor.merge_size,
            pos,
        )
        if grid_seen is None:
            grid_seen = grid.tolist()
        if grid_seen != grid.tolist():
            raise ValueError("Changed visual grid")
        odds[state] = margins(ctx, (emb, pos), paths, shared)
        if state in ("a", "b", "balanced", "hidden"):
            sites, early = partition(grid, geometry["suffix_start"], emb.shape[1])
            mixed = mixed_visual(emb[:2], pos[:, :2], sites)
            effect = margins(ctx, mixed, paths, shared)
            effect["early"] = early
            effect["cache"] = cache_contrast(
                ctx,
                emb[:2],
                pos[:, :2],
                sites,
                paths[0][:shared],
                [p[shared] for p in paths],
            )
            routes[state] = effect
    for side in ("a", "b", "isolated"):
        batch = ctx.prepare([images[k, side] for k in STATES], "text")
        free[side] = list(ctx.greedy(batch, limit=48))
    return dict(
        paths=paths,
        shared=shared,
        native=native,
        grid=grid_seen,
        free=free,
        odds=odds,
        routes=routes,
    )

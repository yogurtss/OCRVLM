"""Cross the source and receiver rows of a visual change before language decoding."""

from __future__ import annotations

import torch

from ..data.natural_edges import CONDITIONS
from .stop_probe import replace_sites, stop_odds, visual_rows


def changes(a, b, grid, count, reverse):
    """Preserve token count, column order, sign and the common energy budget."""
    if a.shape != b.shape or a.ndim != 2 or grid.ndim != 2 or not 1 <= count <= len(grid) // 2:
        raise ValueError("Inconsistent source, receiver or grid")
    sites = dict(t=grid[:count].flatten(), b=grid[-count:].flatten())
    donor, target = (a, b) if reverse else (b, a)
    delta = {k: donor[idx].float() - target[idx].float() for k, idx in sites.items()}
    size = torch.stack([d.norm() for d in delta.values()])
    if not torch.isfinite(size).all() or size.min() <= 0:
        raise ValueError("Invalid or empty edge differences")
    budget = size.min()
    identity = replace_sites(target, target, grid.flatten())
    if not torch.equal(identity, target):
        raise ValueError("Invalid identity")
    views = dict(reference=target, identity=identity)
    for key, idx in sites.items():
        views["raw_" + key] = replace_sites(target, donor, idx)
    actual = {}
    for origin, vector in delta.items():
        vector = vector * (budget / vector.norm())
        rolled = vector.roll(max(1, vector.size(1) // 3), dims=1)
        for label, update in (("matched", vector), ("rolled", rolled)):
            for destination, idx in sites.items():
                name = label + "_" + origin + destination
                view = target.clone()
                view[idx] = (target[idx].float() + update).to(view.dtype)
                views[name] = view
                actual[name] = (view[idx].float() - target[idx].float()).norm() / budget
    ratios = torch.stack(list(actual.values())).tolist()
    return views, dict(source_norm=size.tolist(), ratios=dict(zip(actual, ratios, strict=True)))


def score(ctx, views, positions, ids):
    """One common batch of 14 conditions and identical teacher-forced histories."""
    x = torch.stack(list(views.values()))
    p = positions[:, :1].expand(-1, len(x), -1).contiguous()
    inputs = ctx.extend((x, p), [ids])
    hidden = ctx.lm(**inputs, use_cache=False).last_hidden_state
    result = {name: {} for name in views}
    errors = []
    for label, step in (("start", 0), ("mid", len(ids) // 2), ("end", len(ids))):
        target = {ids[step]} if step < len(ids) else ctx.eos
        scores = ctx.head(hidden[:, x.size(1) - 1 + step]).float()
        if not torch.isfinite(scores).all():
            raise ValueError("Non-finite endpoint logits")
        errors.append((scores[0] - scores[1]).abs().max())
        odds = stop_odds(scores, target).tolist()
        for name, value in zip(result, odds, strict=True):
            result[name][label] = value
    return result, float(torch.stack(errors).max())


@torch.inference_mode()
def measure(ctx, images, reference, earlier):
    ids = ctx.encode(reference)
    if len(ids) < 2 or len(ids) != earlier["tokens"] or (
        ctx.tok.decode(ids, skip_special_tokens=True) != reference
    ):
        raise ValueError("Non-reproducible answer positions")
    if len(images) != 4 or len({im.size for im in images}) != 1:
        raise ValueError("Four same-canvas sources required")
    batch = ctx.prepare(images, "text")
    x, pos = ctx.visual(batch)
    grid = visual_rows(
        batch, ctx.model.config.image_token_id, ctx.proc.image_processor.merge_size, pos
    )
    if list(grid.shape) != earlier["grid"] or x.size(1) != earlier["prompt"]:
        raise ValueError("Changed processor grid")
    mask = batch["input_ids"][0] != ctx.model.config.image_token_id
    if not torch.equal(x[:, mask], x[:1, mask].expand(4, -1, -1)):
        raise ValueError("Prompt embeddings differ")
    records = []
    for count in (1, 2):
        for reverse in (False, True):
            views, norms = changes(x[0], x[3], grid, count, reverse)
            views.update(hide_top=x[1], hide_bottom=x[2])
            results, error = score(ctx, views, pos, ids)
            if error > 0.04:
                raise ValueError(f"Identity copy changed logits: {error}")
            ref = CONDITIONS[3 if reverse else 0]
            drift = max(
                abs(results[view][query] - earlier["observed"][name][query])
                for view, name in (
                    ("reference", ref), ("hide_top", "hide_top"), ("hide_bottom", "hide_bottom")
                ) for query in ("start", "end")
            )
            records.append(dict(
                count=count, reverse=reverse, result=results, identity=error,
                drift=drift, **norms,
            ))
    return records

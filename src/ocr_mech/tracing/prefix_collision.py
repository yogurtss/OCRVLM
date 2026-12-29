"""Cross the upper row with the same lower target, its first IDs and the prefill source."""

from __future__ import annotations

import torch

from .free_routes import identity_error, mix
from .row_identity import decode
from .stop_probe import visual_rows
from .stop_routes import prefix_cache, recurrent

SCENES = ("same", "distinct")


def layout(route):
    """Sources 0/1 are two full images, 2/3/4 are lower rows and 5/6 are upper rows."""
    if route not in ("P", "PR"):
        raise ValueError(f"Unknown route {route}")
    sources = dict(
        target=(2, 2, 2), duplicate=(2, 2, 2),
        mate=(3, 3, 3), other=(4, 4, 4), mate_top=(5, 5, 5), other_top=(6, 6, 6),
    )
    copy = {}
    for i, scene in enumerate(SCENES):
        prefix = scene + "."
        for name, donor in (("full", i), ("aligned", 2), ("matched", 3), ("foreign", 4)):
            state = (i, donor, donor if route == "PR" else i)
            sources[prefix + name] = state
            sources[prefix + name + "_one"] = state
            copy[prefix + name + "_one"] = ("target", 1)
        sources[prefix + "full_two"] = (i, i, i)
        copy[prefix + "full_two"] = ("target", 2)
        sources[prefix + "self"] = (i, i, i)
        copy[prefix + "self"] = (prefix + "full", 2)
    return sources, copy


@torch.inference_mode()
def generate(ctx, views, limit=160):
    if len(views) != 7 or len({im.size for im in views}) != 1 or limit < 3:
        raise ValueError("Expected seven aligned views and room for a continuation")
    batch = ctx.prepare(views, "text")
    emb, pos = ctx.visual(batch)
    token = ctx.model.config.image_token_id
    grid = visual_rows(batch, token, ctx.proc.image_processor.merge_size, pos)
    if int(grid.max()) >= emb.shape[1] - 1 or not batch["attention_mask"].all():
        raise ValueError("Expected an aligned non-image query")
    if not torch.equal(pos, pos[:, :1].expand_as(pos)):
        raise ValueError("Unequal position IDs")
    if not torch.equal(emb[:, -1], emb[:1, -1].expand_as(emb[:, -1])):
        raise ValueError("Unequal final queries")
    visual = batch["input_ids"][0, :-1] == token
    cache = prefix_cache(
        ctx, dict(inputs_embeds=emb, position_ids=pos, attention_mask=batch["attention_mask"])
    )
    if identity_error(cache, visual, len(emb)):
        raise ValueError("Cache self replacement failed")
    routes = ("P", "PR") if any(recurrent(layer) for layer in cache.layers) else ("P",)
    out = {}
    for route in routes:
        sources, rules = layout(route)
        n = len(sources)
        result = decode(
            ctx,
            emb[:1, -1:].expand(n, -1, -1).contiguous(),
            pos[:, :1, -1:].expand(-1, n, -1).contiguous(),
            batch["attention_mask"][:1].expand(n, -1).contiguous(),
            mix(cache, visual, torch.tensor(list(sources.values()), device=emb.device)),
            list(sources), rules, limit,
        )
        for item in result["reads"].values():
            item["tail"] = ctx.proc.decode(item["ids"][2:], skip_special_tokens=True)
        out[route] = result
    return out

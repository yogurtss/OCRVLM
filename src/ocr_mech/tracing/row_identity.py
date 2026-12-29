"""Cross content and location of the prefill state, then isolate the first output token."""

from __future__ import annotations

import torch
from PIL import Image

from .free_routes import identity_error, mix
from .stop_probe import visual_rows
from .stop_routes import prefix_cache, recurrent


def layout(route):
    """Image sources are AB, A-top, B-bottom, B-top, A-bottom, C-top, D-bottom and white."""
    if route not in ("P", "R", "PR"):
        raise ValueError("Unknown exchange route")

    def assign(src, base=0):
        return (base, src if "P" in route else base, src if "R" in route else base)

    full = (0, 0, 0)
    sources = {"full": full, "duplicate": full}
    copy = {}
    for role, home, moved, donor in (("top", 1, 4, 5), ("bottom", 2, 3, 6)):
        primary = assign(home)
        variants = dict(
            aligned=primary,
            moved=assign(moved),
            foreign=assign(donor),
            blank=assign(home, 7),
            isolated=(home,) * 3,
            foreign_read=(donor,) * 3,
            first=full,
            first_three=full,
            isolated_first=full,
            late=primary,
            self=primary,
        )
        sources.update({role + "." + k: s for k, s in variants.items()})
        copy.update(
            {
                role + ".first": (role + ".aligned", 1),
                role + ".first_three": (role + ".aligned", 3),
                role + ".isolated_first": (role + ".isolated", 1),
                role + ".late": ("full", 1),
                role + ".self": (role + ".aligned", 3),
            }
        )
    return sources, copy


def forced_indices(names, rules):
    """All rows borrow tokens from a simultaneously decoded unforced row."""
    if len(names) != len(set(names)) or not rules or set(rules) - set(names):
        raise ValueError("Bad generation labels")
    if any(src not in names or src in rules or n <= 0 for src, n in rules.values()):
        raise ValueError("Only unforced prefixes are allowed")
    steps = max(n for _, n in rules.values())
    return [
        [
            names.index(rules[k][0]) if k in rules and step < rules[k][1] else i
            for i, k in enumerate(names)
        ]
        for step in range(steps)
    ]


def decode(ctx, query, pos, mask, cache, names, rules, limit):
    """Copy only the emitted IDs. Each row always retains its own autoregressive cache."""
    device = query.device
    indices = torch.tensor(forced_indices(names, rules), device=device)
    eos = torch.tensor(sorted(ctx.eos), device=device)
    alive = torch.ones(len(names), device=device, dtype=torch.bool)
    steps = []
    for k in range(limit):
        out = ctx.lm(
            inputs_embeds=query,
            position_ids=pos + k,
            attention_mask=mask,
            past_key_values=cache,
            use_cache=True,
        )
        logits = ctx.head(out.last_hidden_state[:, -1]).float()
        if not k:
            check = float((logits[0] - logits[1]).abs().amax())
        best, chosen = logits.max(dim=-1)
        if not torch.isfinite(best).all():
            raise ValueError("Non-finite generation score")
        if k < len(indices):
            chosen = chosen.index_select(0, indices[k])
        steps.append(chosen)
        alive &= ~torch.isin(chosen, eos)
        if not alive.any():
            break
        cache = out.past_key_values
        query = ctx.lm.embed_tokens(torch.where(alive, chosen, eos[0])[:, None])
        mask = torch.cat((mask, mask.new_ones(len(names), 1)), 1)
    result = {}
    for name, row in zip(names, torch.stack(steps, dim=1).tolist(), strict=True):
        end = next((j for j, t in enumerate(row) if t in ctx.eos), len(row))
        result[name] = dict(
            ids=row[:end],
            pred=ctx.proc.decode(row[:end], skip_special_tokens=True),
            truncated=end == limit,
        )
    for name, (source, n) in rules.items():
        if result[name]["ids"][:n] != result[source]["ids"][:n]:
            raise ValueError("Incorrect prefix copied")
    return dict(first_drift=check, reads=result)


@torch.inference_mode()
def generate(ctx, original, rotated, donors, limit=160):
    """Every permutation has the same visual grid, query and position IDs."""
    views = [*original, *rotated[1:], *donors[1:], Image.new("RGB", original[0].size, "white")]
    if len(views) != 8 or len({im.size for im in views}) != 1 or limit < 3:
        raise ValueError("Need aligned views and at least three output tokens")
    batch = ctx.prepare(views, "text")
    emb, pos = ctx.visual(batch)
    token_id = ctx.model.config.image_token_id
    grid = visual_rows(batch, token_id, ctx.proc.image_processor.merge_size, pos)
    if int(grid.max()) >= emb.size(1) - 1 or not batch["attention_mask"].all():
        raise ValueError("Unexpected query/mask")
    if not torch.equal(emb[:, -1], emb[:1, -1].expand_as(emb[:, -1])):
        raise ValueError("Final query is not fixed")
    visual = batch["input_ids"][0, :-1] == token_id
    inputs = dict(inputs_embeds=emb, position_ids=pos, attention_mask=batch["attention_mask"])
    cache = prefix_cache(ctx, inputs)
    identity = identity_error(cache, visual, len(emb))
    if identity:
        raise ValueError("Cache self replacement failed")
    routes = ("P", "R", "PR") if any(recurrent(layer) for layer in cache.layers) else ("P",)
    outputs = {}
    for route in routes:
        sources, rules = layout(route)
        n = len(sources)
        assigned = mix(cache, visual, torch.tensor(list(sources.values()), device=emb.device))
        outputs[route] = decode(
            ctx,
            emb[:1, -1:].expand(n, -1, -1).contiguous(),
            pos[:, :1, -1:].expand(-1, n, -1).contiguous(),
            batch["attention_mask"][:1].expand(n, -1).contiguous(),
            assigned,
            list(sources),
            rules,
            limit,
        )
        del assigned
    return dict(grid=list(grid.shape), identity=identity, routes=outputs)

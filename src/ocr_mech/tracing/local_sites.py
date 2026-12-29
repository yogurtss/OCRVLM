"""Unbatched projection edits and a separate, fixed-history source readout."""

from __future__ import annotations

import math

import torch
from torch.nn.functional import pad

from ..interventions.spatial_contrast import generate_hncd, resolve_eos_ids
from .line_cursor import visual_grid
from .margin_continuation import encode
from .pixel_support import calibrate, split_views, support
from .stop_probe import replace_sites


def transcribe(ctx, state, positions, mask, limit):
    """One unpadded prompt including its final query, then single-ID cached decoding."""
    if state.ndim != 2 or mask.shape != (1, len(state)) or not mask.all() or limit <= 0:
        raise ValueError("Expected one complete prompt and a positive generation budget")
    if positions.ndim != 3 or positions.shape[1:] != mask.shape:
        raise ValueError("Different multimodal positions")
    stop = resolve_eos_ids(ctx.model, ctx.tok)
    ids, cache = [], None
    query, coord = state[None], positions
    for step in range(limit):
        call = dict(inputs_embeds=query, position_ids=coord, attention_mask=mask, use_cache=True)
        if step:
            call["past_key_values"] = cache
        output = ctx.lm(**call)
        logits = ctx.head(output.last_hidden_state[:, -1:, :])[0, 0].float()
        token = int(logits.argmax())
        if not torch.isfinite(logits[token]):
            raise ValueError("Nonfinite predicted score")
        if token in stop:
            break
        ids.append(token)
        if len(ids) == limit:
            break
        cache = output.past_key_values
        query = ctx.lm.embed_tokens(mask.new_full((1, 1), token, dtype=torch.long))
        coord = positions[..., -1:] + step + 1
        mask = pad(mask, (0, 1), value=1)
    return dict(pred=ctx.proc.decode(ids, skip_special_tokens=True), ids=ids, truncated=len(ids) == limit)


def native(ctx, batch, limit):
    ids, changes = generate_hncd(
        ctx.model, batch, resolve_eos_ids(ctx.model, ctx.tok), None, alpha=0.0,
        reference_mode="none", tokenizer=ctx.tok, max_new_tokens=limit,
        merge_size=ctx.proc.image_processor.merge_size,
    )
    if changes:
        raise ValueError("The native control changed the greedy decision")
    return dict(pred=ctx.proc.decode(ids, skip_special_tokens=True), ids=ids, truncated=len(ids) == limit)


def partition(ctx, original, changed, maps):
    if original.size != changed.size:
        raise ValueError("Only same-canvas edits are valid")
    x, y = (ctx.prepare([v], "text") for v in (original, changed))
    for name in ("input_ids", "image_grid_thw", "attention_mask"):
        if not torch.equal(x[name], y[name]):
            raise ValueError("The two images require the same positions")
    a, coordinates = ctx.visual(x)
    b, other = ctx.visual(y)
    if not torch.equal(coordinates, other):
        raise ValueError("The decoder distinguished the grids")
    grid = visual_grid(ctx, x, coordinates)
    shape = tuple(grid.shape)
    if shape not in maps:
        maps[shape] = calibrate(ctx.proc.image_processor, *shape)
    mapping, size = maps[shape]
    first, second = (p["pixel_values"] for p in (x, y))
    if first[0].numel() != size:
        raise ValueError("Different patch size")
    local, context = support(first, second, mapping.to(grid.device), grid)
    return x, y, a[0], b[0], coordinates, local, context


def interpolate(original, changed, indices, value):
    """Exact endpoints, interpolation from the same original at all interior strengths."""
    if not 0 <= value <= 1:
        raise ValueError("Extrapolation is not a control")
    if value == 1:
        return replace_sites(original, changed, indices)
    out = original.clone()
    out[indices] = torch.lerp(
        original[indices].float(), changed[indices].float(), value
    ).to(out.dtype)
    return out


def dose_views(a, b, local, context, copies):
    views = dict(
        original=a, duplicate=replace_sites(a, a, local), swapped=b,
        local=copies["local"], context=copies["context"], forward=copies["forward"],
        backward=copies["backward"], equal_local=copies["equal_local"],
        equal_context=copies["equal_context"],
    )
    target = (b[local].float() - a[local].float()).norm()
    errors = []
    for j in (1, 2, 3):
        view = interpolate(a, b, local, j / 4)
        views[f"local_{j}"] = view
        views[f"joint_{j}"] = replace_sites(view, b, context)
        if target > 0:
            ratio = (view[local].float() - a[local].float()).norm() / target
            errors.append(abs(float(ratio) - j / 4))
    return views, max(errors, default=0.0)


def continuation(ctx, visual, positions, previous, tokens):
    ids = previous + tokens
    repeats = len(visual)
    coordinates = positions.expand(-1, repeats, -1).contiguous()
    call = ctx.extend((visual, coordinates), [ids[:-1]])
    states = ctx.lm(**call, use_cache=False).last_hidden_state[:, -len(tokens):]
    gold = torch.tensor(tokens, device=states.device)
    lps, hits = [], []
    for start in range(0, len(tokens), 2):
        dist = ctx.head(states[:, start:start + 2]).float()
        target = gold[start:start + 2].expand(repeats, -1)
        lps.append(dist.gather(-1, target[..., None]).squeeze(-1) - dist.logsumexp(-1))
        hits.append(dist.argmax(-1) == target)
    lp = torch.cat(lps, dim=1)
    if not torch.isfinite(lp).all():
        raise ValueError("Invalid source scores")
    return lp, torch.cat(hits, dim=1)


def conditional(ctx, views, positions, prefix, text):
    path = encode(ctx, prefix, text)
    if "excluded" in path:
        return path
    names = list(views)
    scores = {}
    for start in range(0, len(names), 5):
        part = names[start:start + 5]
        projected = torch.stack([views[k] for k in part])
        lp, hits = continuation(ctx, projected, positions, path["prefix"], path["tokens"])
        for k, p, ok in zip(part, lp.tolist(), hits.tolist(), strict=True):
            scores[k] = dict(logp=p, correct=ok)
    return dict(scores=scores, size=len(path["tokens"]))


@torch.inference_mode()
def free(ctx, original, swapped, maps, limit=160):
    """Construct and decode the six conditions before accepting any reference strings."""
    x, y, a, b, pos, local, context = partition(ctx, original, swapped, maps)
    copies, info = split_views(a, b, local, context, controls=True)
    all_sites = torch.cat((local, context))
    states = dict(
        duplicate=replace_sites(a, a, all_sites), whole=replace_sites(a, b, all_sites),
        local=copies["local"], context=copies["context"],
    )
    if not torch.equal(states["whole"], b) or not torch.equal(states["duplicate"], a):
        raise ValueError("Incomplete replacement")
    reads = dict(original=native(ctx, x, limit), swapped=native(ctx, y, limit))
    for k, state in states.items():
        reads[k] = transcribe(ctx, state, pos, x["attention_mask"], limit)
    views, error = dose_views(a, b, local, context, copies)
    if not math.isfinite(error):
        raise ValueError("Invalid dose")
    return dict(reads=reads, dose_error=error, geometry=info), (views, pos)


@torch.inference_mode()
def given_history(ctx, prepared, host, own, alien, side):
    if side not in ("above", "below"):
        raise ValueError("Expected a known orientation")
    prefix = host + "\n" if side == "below" else ""
    return {
        k: conditional(ctx, *prepared, prefix, text)
        for k, text in (("own", own), ("alien", alien))
    }

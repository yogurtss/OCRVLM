"""Locate one competing read, branch until it rejoins the draft, and probe its image support."""

from __future__ import annotations

import math
import re
from contextlib import contextmanager

import numpy as np
import torch
from PIL import Image, ImageFilter
from scipy.ndimage import map_coordinates

from .anchored import aligned_tail
from .guarded import content_edit

DEFAULT_MARGIN = math.log(4)


@contextmanager
def observe(module):
    captured = {}

    def record(_m, args, kwargs):
        captured["hidden"] = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        captured["rope"] = kwargs["position_embeddings"]

    hook = module.register_forward_pre_hook(record, with_kwargs=True)
    try:
        yield captured
    finally:
        hook.remove()


def peaks(module, captured, heads, prompt, visual, grid, steps):
    """Recover native, pre-dropout attention for just the requested queries."""
    from transformers.models.paddleocr_vl.modeling_paddleocr_vl import (
        apply_multimodal_rotary_pos_emb,
    )

    h = captured["hidden"]
    dim = module.head_dim
    group = module.num_key_value_groups
    indices = torch.tensor(heads, dtype=torch.long, device=h.device)
    if not heads or min(heads) < 0 or max(heads) >= module.num_heads:
        raise ValueError("Invalid localization head")

    def proj(layer):
        return layer(h).view(1, h.size(1), -1, dim).transpose(1, 2)

    q, k = apply_multimodal_rotary_pos_emb(
        proj(module.q_proj)[:, indices],
        proj(module.k_proj)[:, indices // group],
        *captured["rope"],
        module.config.rope_parameters["mrope_section"],
    )
    query = prompt - 1 + steps
    lp = (q[0, :, query].float() @ k[0].float().transpose(-2, -1)) * module.scaling
    future = torch.arange(h.size(1), device=h.device)[None, :] > query[:, None]
    weights = lp.masked_fill(future, -torch.inf).softmax(-1)[:, :, visual].mean(0)
    ny, nx = grid
    weights = weights.reshape(len(steps), ny, nx)
    x = (weights.sum(1).argmax(1).float() + 0.5) / nx
    y = (weights.sum(2).argmax(1).float() + 0.5) / ny
    return torch.stack([x, y, weights.sum((1, 2))], -1).tolist()


def branches(lm, head, prompt_pos, cache, draft_len, starts, tokens, count):
    """Generate short, independent greedy suffixes with one immutable draft prefix."""
    device = tokens.device
    num = len(tokens)
    base = prompt_pos.size(-1)
    initial = torch.arange(base + draft_len, device=device)[None, :] < (base + starts)[:, None]
    self_only = torch.eye(num, device=device, dtype=torch.bool)
    mask = torch.cat([initial, self_only.repeat(1, count)], dim=-1)
    embed = lm.embed_tokens(tokens[None])
    bias = embed.new_zeros(mask.shape).masked_fill_(~mask, torch.finfo(embed.dtype).min)[None, None]
    first = prompt_pos[..., -1:] + 1 + starts
    proposals = [tokens]
    for i in range(count - 1):
        out = lm(
            inputs_embeds=embed,
            position_ids=first + i,
            attention_mask=bias[..., : base + draft_len + num * (i + 1)],
            past_key_values=cache,
            use_cache=True,
        )
        cache = out.past_key_values
        tokens = head(out.last_hidden_state[0]).argmax(-1)
        proposals.append(tokens)
        embed = lm.embed_tokens(tokens[None])
    return torch.stack(proposals, -1).tolist()


def rejoin(draft, path, eos, anchor=3):
    """Prefer the earliest common right context. EOS is always a sufficient anchor."""
    original = draft + [eos]
    options = []
    for i in range(1, len(path)):
        if path[i - 1] == eos:
            break
        for j in range(min(len(original), len(path) + 1)):
            right = original[j : j + anchor]
            if right == path[i : i + len(right)]:
                options.append((i + j, abs(i - j), i, j))
    if options:
        _, _, i, j = min(options)
        return path[:i] + draft[j:]


def formula_edit(a, b):
    """A single glyph or a complete unit script. Freeze macro names and environments."""
    if not a or not b or a == b or "�" in a + b or re.search(r"\\(?:begin|end|tag|label)\b", a + b):
        return
    if re.findall(r"\\[A-Za-z]+|\\.", a) != re.findall(r"\\[A-Za-z]+|\\.", b):
        return
    left = 0
    while left < min(len(a), len(b)) and a[left] == b[left]:
        left += 1
    suffix = 0
    while suffix < min(len(a), len(b)) - left and a[-1 - suffix] == b[-1 - suffix]:
        suffix += 1
    x, y = a[left : len(a) - suffix], b[left : len(b) - suffix]
    for s in (a, b):
        depth = 0
        for ch in re.sub(r"\\.", "", s):
            depth += (ch == "{") - (ch == "}")
            if depth < 0:
                return
        if depth:
            return
    if not x or not y:
        if re.fullmatch(r"[_^]\{[A-Za-z0-9]\}", x or y) and left and a[left - 1].isalnum():
            return "script"
        return
    # A brace may pass one changed symbol, e.g. y_{22}-1 -> y_{2}=-1.
    glyph = r"[a-zA-Z0-9=+<>-]"
    if (
        len(re.findall(glyph, x)) == len(re.findall(glyph, y)) == 1
        and re.sub(glyph, "", x) == re.sub(glyph, "", y)
        and not re.sub(glyph + "|[{}]", "", x + y)
    ):
        return "atom"


def single_edit(base, pred, task):
    if task == "formula":
        return formula_edit(base, pred)
    if len(base) != len(pred) or not content_edit(base, pred, task):
        return
    diff = [i for i, (x, y) in enumerate(zip(base, pred, strict=True)) if x != y]
    if len(diff) == 1:
        return "glyph"
    if len(diff) == 2 and diff[0] + 1 == diff[1]:
        i = diff[0]
        if base[i : i + 2] == pred[i : i + 2][::-1]:
            return "swap"


def proposals(c, im, task, base, ids, limit, layer, heads, min_prob, max_sites, steps):
    batch = c.prepare([im], task)
    visual = (batch["input_ids"][0] == c.model.config.image_token_id).nonzero().flatten()
    _, h, w = batch["image_grid_thw"][0].tolist()
    merge = c.proc.image_processor.merge_size
    grid = (h // merge, w // merge)
    if grid[0] * grid[1] != len(visual):
        raise ValueError("Visual grid mismatch")
    emb, pos = c.visual(batch)
    inp = c.extend((emb, pos), [ids])
    module = c.lm.layers[layer].self_attn
    with observe(module) as captured:
        out = c.lm(**inp, use_cache=True)
    hidden = out.last_hidden_state[0, emb.size(1) - 1 : -1]
    # Rank the best distinct token at each fork under the *original* image.
    labels = torch.tensor(ids, device=emb.device)
    allvals = []
    for k in range(0, len(ids), 64):
        lp = c.head(hidden[k : k + 64]).float().log_softmax(-1)
        lp.scatter_(1, labels[k : k + 64, None], -torch.inf)
        v, t = lp.max(1)
        allvals.append(torch.stack([v, t], 1))
    choices = torch.cat(allvals)
    positions = (choices[:, 0] >= math.log(min_prob)).nonzero().flatten()
    if not len(positions):
        return [], 0, grid
    positions = positions[choices[positions, 0].argsort(descending=True, stable=True)[:max_sites]]
    tokens = choices[positions, 1].long()
    xy = peaks(module, captured, heads, emb.size(1), visual, grid, positions)
    tails = branches(c.lm, c.head, pos, out.past_key_values, len(ids), positions, tokens, steps)
    result = []
    seen = {base}
    reserved = set(c.tok.all_special_ids)
    for i, path, (x, y, mass) in zip(positions.tolist(), tails, xy, strict=True):
        suffix = rejoin(ids[i:], path, c.tok.eos_token_id)
        if suffix is None:
            continue
        alt = ids[:i] + suffix
        if len(alt) >= limit or reserved.intersection(alt):
            continue
        pred = c.tok.decode(alt, skip_special_tokens=True)
        if pred in seen:
            continue
        seen.add(pred)
        kind = single_edit(base, pred, task)
        if not kind:
            continue
        seq = c.encode(pred)
        if len(seq) >= limit or c.tok.decode(seq, skip_special_tokens=True) != pred:
            continue
        if seq == ids or aligned_tail(ids, seq, c.tok.eos_token_id, 1)[0] != i:
            continue
        result.append(
            dict(pred=pred, pos=i, center=[x, y], visual_mass=mass, op=kind, n_tokens=len(seq))
        )
    return result, len(tails), grid


def window(im, grid, center):
    x, y = center
    w, h = im.size
    ny, nx = grid
    gw, gh = w / nx, h / ny
    sigma = max(0.75, min(0.17 * h, 0.88 * gh))
    a = max(2, min(0.16 * w, 2.25 * gw))
    b = max(2, min(0.5 * h, 2.25 * gh))

    def bbox(cx):
        l = round(min(w - 2 * a, max(0, cx * w - a)))
        t = round(min(h - 2 * b, max(0, y * h - b)))
        return (l, t, l + round(2 * a), t + round(2 * b))

    near = bbox(x)
    far = bbox(1 if x < 0.5 else 0)
    whole = im.filter(ImageFilter.GaussianBlur(float(sigma)))

    def patch(where):
        c = im.copy()
        c.paste(whole.crop(where), where)
        return c

    return [im, patch(near), patch(far)], near, far


def axis(n, orig, t, power, stride):
    sample = np.arange(n * 5) + 0.5
    weights = 1.0 + power * np.exp(
        -0.5 * ((sample - t * n * 5) / min(0.16 * n * 5, 1.55 * stride * 5)) ** 2
    )
    acc = np.r_[0, weights.cumsum()]
    ix = np.interp((np.arange(n) + 0.5) / n * acc[-1], acc, np.arange(len(acc)) / (5 * n))
    return ix * orig - 0.5


def zooms(im, grid, center, stride):
    arr = np.asarray(im)
    x, y = center

    def warp(x, y, v):
        a = axis(grid[0] * stride, arr.shape[0], y, v, stride)
        b = axis(grid[1] * stride, arr.shape[1], x, 1, stride)
        z = np.stack(np.broadcast_arrays(a[:, None], b[None, :]))
        return Image.fromarray(
            np.stack(
                [map_coordinates(ch, z, order=1, mode="nearest") for ch in arr.transpose(2, 0, 1)],
                axis=-1,
            )
        )

    return [warp(x, y, 1), warp(1 - x, 1 - y, 1), warp(x, y, 0), warp(1 - x, 1 - y, 0)]


def paired(c, v, pairs, i):
    n = len(v[0])
    size = max(len(b) for b in pairs)
    padded = [t + [c.tok.eos_token_id] * (size - len(t)) for t in pairs]
    ids = torch.tensor(padded, device=c.device)
    inp = c.extend(v, [t[:-1] for t in padded])
    h = c.lm(**inp, use_cache=False).last_hidden_state[:, v[0].size(1) + i - 1 :]
    labels = ids[:, i:].repeat_interleave(n, dim=0)
    mask = (
        torch.arange(i, size, device=c.device)[None, :]
        < torch.tensor([len(t) for t in pairs], device=c.device)[:, None]
    )
    scores = torch.cat(
        [
            c.head(t).float().log_softmax(-1).gather(2, q.unsqueeze(-1)).squeeze(-1)
            for t, q in zip(h.split(8, 0), labels.split(8, 0), strict=True)
        ]
    )
    scores = (scores * mask.repeat_interleave(n, dim=0)).view(len(pairs), n, -1)
    diff = scores[1] - scores[0]
    return diff.sum(-1).tolist(), diff[:, 0].tolist()


def signal(scores, mode, clip):
    """A local image transformation is compared to the same operation displaced."""
    b, hide, far, zoom, reflected, horizontal, reflected_x = scores
    drop = b + min(clip, min(b, far) - hide)
    improved = min(zoom, horizontal) if zoom > reflected and horizontal > reflected_x else -math.inf
    return {
        "loss": drop,
        "zoom": improved,
        "raw": b,
        "near": b + min(clip, b - hide),
        "wrong": b + min(clip, min(b, hide) - far),
        "zoom_raw": min(zoom, horizontal),
        "zoom_wrong": min(reflected, reflected_x),
        "single": zoom,
        "joint": max(drop, improved),
    }[mode]


def value(edit, mode="consistent", clip=5):
    """Only count support when the fork and the full edit pass the same test."""
    if mode == "first":
        return signal(edit["first"], "joint", clip)
    if mode == "whole":
        return signal(edit["effects"], "joint", clip)
    if mode == "consistent":
        # Form the minimum *within* a channel. A zoom win on one path and
        # a blur win on the other do not corroborate each other.
        return max(value(edit, which, clip) for which in ("zoom", "loss"))
    return min(signal(edit[key], mode, clip) for key in ("first", "effects"))


def choose(items, mode="consistent", clip=5, margin=DEFAULT_MARGIN):
    best = max(items, key=lambda t: value(t, mode, clip), default=None)
    return best if best and value(best, mode, clip) > margin else None


@torch.inference_mode()
def focus(
    c,
    image,
    task,
    cached,
    limit,
    *,
    layer=12,
    read_heads=(4, 12, 13),
    min_prob=0.05,
    max_sites=4,
    steps=10,
    horizon=6,
    max_checks=2,
    clip=5,
    margin=DEFAULT_MARGIN,
):
    if (
        min(steps - 1, max_checks, max_sites, horizon) < 1
        or clip < 0
        or not 0 < min_prob < 1
        or not 0 <= layer < len(c.lm.layers)
    ):
        raise ValueError("Invalid local read budget or layer")
    base = cached["pred"]
    stats = dict(triggers=0, edits=[], sites=0)
    default = (base, cached["n_tokens"], stats)
    if (
        min(image.size) < 8
        or not base
        or cached["at_limit"]
        or task not in ("text", "table", "formula")
    ):
        return default
    ids = c.encode(base)
    if not ids or len(ids) >= limit or c.tok.decode(ids, skip_special_tokens=True) != base:
        return default
    edits, num, grid = proposals(
        c, image, task, base, ids, limit, layer, read_heads, min_prob, max_sites, steps
    )
    stats.update(sites=num, eligible=len(edits))
    for a in edits[:max_checks]:
        seq = c.encode(a["pred"])
        i, _, _, end, tail = aligned_tail(ids, seq, c.tok.eos_token_id, horizon)
        views, near, far = window(image, grid, a["center"])
        processor = c.proc.image_processor
        stride = processor.merge_size * processor.patch_size
        views += zooms(image, grid, a["center"], stride)
        batch = c.prepare(views, task)
        shapes = batch["image_grid_thw"]
        if not torch.equal(shapes, shapes[0:1].expand_as(shapes)):
            raise ValueError("Mismatched visual sampling grids")
        visual = c.visual(batch)
        effects, first = paired(c, visual, [(ids + [c.tok.eos_token_id])[:end], seq[:i] + tail], i)
        stats["edits"].append(dict(a, effects=effects, first=first, near=near, far=far))
    selected = choose(stats["edits"], clip=clip, margin=margin)
    if not selected:
        return default
    return selected["pred"], selected["n_tokens"], dict(stats, triggers=1)

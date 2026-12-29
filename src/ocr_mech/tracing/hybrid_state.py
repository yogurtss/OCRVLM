"""Separate the two kinds of state held by each linear-attention layer at a fixed query."""

from __future__ import annotations

from copy import deepcopy

import torch

from ..data.natural_edges import CONDITIONS
from .natural_edges import prefix
from .stop_probe import stop_odds, visual_rows
from .stop_routes import exchange, group_ids, last_logits, prefix_cache, recurrent

C, D = 8, 16


def mixed_cache(clean, original, groups, selection):
    """I,P,H are K/V positions. C,D are the full convolution and recurrent states."""
    if not 0 <= selection < 32:
        raise ValueError("Expected five binary factors")
    # exchange deep-copies the linear layers. They can be updated in place by the model.
    mixed = exchange(clean, original, groups, selection & 15)
    if not any(recurrent(layer) for layer in mixed.layers):
        raise ValueError("No linear-attention state")
    for a, b, c in zip(clean.layers, original.layers, mixed.layers, strict=True):
        if not recurrent(c):
            continue
        for attr in ("conv_states", "recurrent_states"):
            src = getattr(a, attr)
            dst = getattr(b, attr)
            if (
                not src
                or src.keys() != dst.keys()
                or any(src[k].shape != dst[k].shape for k in src)
            ):
                raise ValueError("Incompatible hybrid caches")
        if bool(selection & C) != bool(selection & D):
            c.recurrent_states = deepcopy((a if selection & D else b).recurrent_states)
    return mixed


def request(context, a, b, groups, ids):
    """Original is all zeros. All bits set restores the isolated reading."""
    if groups.numel() + 1 != a["inputs_embeds"].size(1) or not torch.equal(
        a["inputs_embeds"][:, -1], b["inputs_embeds"][:, -1]
    ):
        raise ValueError("Query changed")
    src = prefix_cache(context, a)
    alt = prefix_cache(context, b)
    old = last_logits(context, a, deepcopy(src))
    restored = last_logits(context, b, deepcopy(alt))
    seen = {}
    mask = 31 if (groups == 4).any() else 27
    logits = []
    for i in range(32):
        bits = i & mask
        if bits not in seen:
            seen[bits] = last_logits(context, a, mixed_cache(alt, src, groups, bits))
        logits.append(seen[bits])
    logits = torch.stack(logits)
    drift = max(float((logits[i] - ref).abs().amax()) for i, ref in ((0, old), (-1, restored)))
    if not drift <= 0.04 or not torch.isfinite(logits).all():
        raise ValueError("Cache endpoint mismatch")
    return dict(identity=drift, odds=stop_odds(logits, ids).tolist())


@torch.inference_mode()
def measure(context, images, truth):
    ids = context.encode(truth)
    if len(ids) < 2 or context.tok.decode(ids, skip_special_tokens=True) != truth:
        raise ValueError("Require at least two reference tokens without re-encoding loss")
    batch = context.prepare(images, "text")
    emb, pos = context.visual(batch)
    grid = visual_rows(
        batch, context.model.config.image_token_id, context.proc.image_processor.merge_size, pos
    )
    p = emb.size(1)
    inputs = [context.extend((emb[i : i + 1], pos[:, :1]), [ids]) for i in range(len(CONDITIONS))]
    x, y = inputs[0], inputs[-1]
    points = {"start": 0, "middle": len(ids) // 2, "end": len(ids)}
    native = []
    for inp in (x, y):
        h = context.lm(**inp, use_cache=False).last_hidden_state
        native.append(context.head(h[0, [p + k - 1 for k in points.values()]]).float())
    kernel = context.model.config.text_config.linear_conv_kernel_dim
    report = {}
    for i, (name, k) in enumerate(points.items()):
        groups = group_ids(grid, p, k) if k else group_ids(grid, p - 1, 1)
        target = {ids[k]} if k < len(ids) else context.eos
        item = request(context, prefix(x, p + k), prefix(y, p + k), groups, target)
        diffs = [
            abs(float(stop_odds(logits[i], target)) - item["odds"][j])
            for logits, j in zip(native, (0, -1), strict=True)
        ]
        report[name] = dict(
            item,
            segmentation=max(diffs),
            intervening_tokens=p + k - 2 - int(grid.max()),
            kernel=int(kernel),
            index=k,
        )
    return report

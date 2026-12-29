"""Infer column positions using other, non-overlapping predictions on the same line."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager

import torch

from ..interventions.focus_replay import observe


def visual_grid(ctx, batch, positions):
    """Require row-major coordinates in the native decoder, including one-row inputs."""
    ids = batch["input_ids"]
    if ids.shape[0] != 1 or positions.ndim != 3 or positions.shape[1:] != ids.shape:
        raise ValueError("Expected one unpadded multimodal prompt")
    indexes = (ids[0] == ctx.model.config.image_token_id).nonzero().flatten()
    t, h, w = batch["image_grid_thw"][0].tolist()
    merge = ctx.proc.image_processor.merge_size
    if t != 1 or h % merge or w % merge or len(indexes) != (h // merge) * (w // merge):
        raise ValueError("Visual grid mismatch")
    grid = indexes.view(h // merge, w // merge)
    xy = positions[-2:, 0, indexes].reshape(2, *grid.shape)
    expected = torch.stack(
        torch.meshgrid(*(torch.arange(n, device=ids.device) for n in grid.shape), indexing="ij")
    )
    if not torch.equal(xy - xy[:, :1, :1], expected):
        raise ValueError("Unrecognized multimodal coordinates")
    return grid


@contextmanager
def attentions(layers, selected=None):
    """Observe only explicit self-attention. Recurrent state is never split."""
    with ExitStack() as stack:
        records = {}
        for layer_id, block in enumerate(layers):
            if selected is not None and layer_id not in selected:
                continue
            attn = getattr(block, "self_attn", None)
            if attn is None:
                continue
            if getattr(attn, "sliding_window", None):
                raise ValueError("Local attention requires its own mask")
            records[layer_id] = (attn, stack.enter_context(observe(attn)))
        if not records or (selected is not None and set(selected) != records.keys()):
            raise ValueError("No compatible attention layer")
        yield records


def query_key(module, record):
    """Recover post-RoPE queries and keys, excluding the output gate for Qwen3.5."""
    h = record["hidden"]
    b, n, _ = h.shape
    d = module.head_dim
    keys = module.k_proj(h).view(b, n, -1, d)
    projected = module.q_proj(h)
    if hasattr(module, "q_norm") and hasattr(module, "k_norm"):
        from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

        queries = projected.view(b, n, -1, d * 2)[..., :d]
        q = module.q_norm(queries).transpose(1, 2)
        k = module.k_norm(keys).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, *record["rope"])
    else:
        from transformers.models.paddleocr_vl.modeling_paddleocr_vl import (
            apply_multimodal_rotary_pos_emb,
        )

        q = projected.view(b, n, -1, d).transpose(1, 2)
        k = keys.transpose(1, 2)
        q, k = apply_multimodal_rotary_pos_emb(
            q, k, *record["rope"], module.config.rope_parameters["mrope_section"]
        )
    if q.shape[1] != module.num_key_value_groups * k.shape[1]:
        raise ValueError("Invalid grouped query configuration")
    return q, k


def column_mass(q, k, scale, grid, queries):
    """For each queried position use the full causal denominator, then sum by column."""
    if q.shape[0] != 1 or k.shape[0] != 1 or q.shape[2:] != k.shape[2:]:
        raise ValueError("Only one self-attention sequence is supported")
    if not len(queries) or q.shape[1] % k.shape[1]:
        raise ValueError("Invalid query indices or group size")
    key = k[0].float().repeat_interleave(q.shape[1] // k.shape[1], dim=0)
    scores = q[0, :, queries].float() @ key.transpose(1, 2) * scale
    mask = torch.arange(k.shape[2], device=k.device)[None, :] > queries[:, None]
    dense = scores.masked_fill_(mask, -torch.inf).softmax(-1)
    return dense[..., grid].sum(-2)


def columns(records, grid, queries, keep=None):
    weights = []
    heads = []
    for layer, (module, capture) in records.items():
        q, k = query_key(module, capture)
        values = column_mass(q, k, module.scaling, grid, queries)
        take = [i for i in range(len(values)) if keep is None or (layer, i) in keep]
        heads.extend((layer, i) for i in take)
        weights.append(values[take])
    if not heads or (keep is not None and set(heads) != keep):
        raise ValueError("Head outside current model")
    return torch.cat(weights), heads


def aligned_queries(tokenizer, ids, text):
    """Map each unbroken generated ID to a character interval. Ignore byte fragments."""
    if not text or not ids or tokenizer.decode(ids, skip_special_tokens=True) != text:
        raise ValueError("Unmatched OCR history")
    prefixes = [""] + [
        tokenizer.decode(ids[:i], skip_special_tokens=True) for i in range(1, len(ids) + 1)
    ]
    return [
        (j, len(a), len(b)) for j, (a, b) in enumerate(zip(prefixes, prefixes[1:]))
        if len(b) > len(a) and text.startswith(a) and text.startswith(b) and "�" not in b
    ]


def locate_heads(weights, aligned, n, left, right):
    """Exclude the tested interval and one neighboring character on either side."""
    if weights.ndim != 3 or not 0 <= left <= right <= n or n == 0:
        raise ValueError("Invalid span or column weights")
    keep = [(step, start) for step, start, end in aligned if end <= left - 1 or start >= right + 1]
    if len(keep) < 3 or weights.shape[0] < 3:
        return [], []
    steps = [step for step, _ in keep]
    width = weights.shape[2]
    target = weights.new_tensor([s + 0.5 for _, s in keep])[:, None] * (width / n)
    error = (torch.arange(width, device=weights.device) + 0.5 - target) / max(1.0, width / n)
    scores = (weights[:, steps] * (-0.5 * error.square()).exp()).sum(-1).mean(-1)
    if not torch.isfinite(scores).all():
        raise ValueError("Nonfinite alignment")
    indices = torch.argsort(scores, descending=True, stable=True)[:3]
    return indices.tolist(), scores[indices].tolist()


def peak(weight, keys, selected):
    matrix = weight[[keys.index(h) for h in selected], -1].mean(0)
    if not torch.isfinite(matrix).all():
        raise ValueError("Nonfinite attention peak")
    return dict(x=(int(matrix.argmax()) + 0.5) / len(matrix), mass=float(matrix.sum()))


def points(ctx, visual, grid, draft, heads, aligned, text, left, right):
    """Re-encode to the precise character before the disagreement, even inside one ID."""
    equal = (min(left, len(text) - 1) + 0.5) / len(text)
    chosen, quality = locate_heads(draft, aligned, len(text), left, right)
    actual = [heads[i] for i in chosen]
    locations = {"uniform": dict(x=equal)}
    legacy = [(12, i) for i in (4, 12, 13)]
    arms = {}
    if set(legacy).issubset(heads):
        arms["fixed"] = legacy
    if actual:
        arms["cursor"] = actual
    else:
        locations["cursor"] = dict(x=equal, fallback=True)
    result = dict(locations=locations, heads=actual, quality=quality)
    if not arms:
        return result
    needed = {k for branch in arms.values() for k in branch}
    prefix = ctx.encode(text[:left]) if left else []
    if ctx.tok.decode(prefix, skip_special_tokens=True) != text[:left]:
        for key in arms:
            locations[key] = dict(x=equal, fallback=True)
        return result
    emb, pos = visual
    inputs = ctx.extend(visual, [prefix]) if prefix else dict(
        inputs_embeds=emb, position_ids=pos,
        attention_mask=torch.ones(emb.shape[:2], dtype=torch.long, device=emb.device),
    )
    wanted = {layer for layer, head in needed}
    with attentions(ctx.lm.layers, wanted) as state:
        ctx.lm(**inputs, use_cache=False)
    query = torch.tensor([emb.shape[1] - 1 + len(prefix)], device=emb.device)
    weights, order = columns(state, grid, query, needed)
    for key, branch in arms.items():
        locations[key] = peak(weights, order, branch)
    return result

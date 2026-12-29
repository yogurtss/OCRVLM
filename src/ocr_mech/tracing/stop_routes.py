"""Exchange past attention keys and values at the final, common OCR query."""

from __future__ import annotations

from copy import copy, deepcopy

import torch

from .stop_probe import stop_odds, visual_rows

GROUPS = ("image", "prompt", "history")


def group_ids(grid, prompt, history):
    """Partition all cached positions. The last emitted ID is the uncached decision query."""
    positions = grid.flatten()
    if history < 1 or positions.numel() == 0:
        raise ValueError("Expected a nonempty grid and query")
    if int(positions.min()) < 0 or int(positions.max()) >= prompt:
        raise ValueError("Image slots outside prompt")
    groups = positions.new_full((prompt + history - 1,), 4)
    groups[:prompt] = 2
    groups[positions] = 1
    return groups


def recurrent(layer):
    """Linear attention has an aggregated state with no addressable token dimension."""
    return hasattr(layer, "conv_states") and hasattr(layer, "recurrent_states")


def exchange(clean, exposed, groups, coalition):
    """Use clean K and V at all included sites, with no mutation of either prefill."""
    limit = 16 if any(map(recurrent, clean.layers)) else 8
    if not 0 <= coalition < limit:
        raise ValueError("Invalid coalition")
    selected = (groups & coalition).bool().view(1, 1, -1, 1)
    result = copy(exposed)
    result.layers = []
    if not clean.layers or len(clean.layers) != len(exposed.layers):
        raise ValueError("Unequal decoder depths")
    for a, b in zip(clean.layers, exposed.layers, strict=True):
        if recurrent(a) != recurrent(b):
            raise ValueError("Layer type mismatch")
        if recurrent(a):
            # Single-token convolution updates the stored state in place.
            result.layers.append(deepcopy(a if coalition & 8 else b))
            continue
        dest = copy(b)
        for attr in ("keys", "values"):
            left, right = getattr(a, attr), getattr(b, attr)
            if (
                left.ndim != 4
                or left.shape != right.shape
                or left.size(-2) != groups.numel()
                or left.size(0) != 1
            ):
                raise ValueError("Requires an unpadded full attention cache")
            setattr(dest, attr, torch.where(selected, left, right))
        result.layers.append(dest)
    return result


def last_logits(context, inputs, cache):
    h = context.lm(
        inputs_embeds=inputs["inputs_embeds"][:, -1:],
        position_ids=inputs["position_ids"][..., -1:],
        attention_mask=inputs["attention_mask"],
        past_key_values=cache,
        use_cache=True,
    ).last_hidden_state
    return context.head(h[0, -1]).float()


def prefix_cache(context, inputs):
    return context.lm(
        inputs_embeds=inputs["inputs_embeds"][:, :-1],
        position_ids=inputs["position_ids"][..., :-1],
        attention_mask=inputs["attention_mask"][:, :-1],
        use_cache=True,
    ).past_key_values


@torch.inference_mode()
def replay_routes(context, batch, ids, names):
    """Run each query in the same batch slot. Compare both endpoints to untouched caches."""
    emb, pos = context.visual(batch)
    grid = visual_rows(
        batch,
        context.model.config.image_token_id,
        context.proc.image_processor.merge_size,
        pos,
    )
    if len(names) != len(emb) or names[0] != "clean" or len(set(names)) != len(names):
        raise ValueError("Need clean then distinct intervention names")
    groups = group_ids(grid, emb.size(1), len(ids))
    output = dict(
        sites={k: int((groups == 1 << i).sum()) for i, k in enumerate(GROUPS)},
        views={},
    )
    inputs = context.extend((emb[:1], pos[:, :1]), [ids])
    cache = prefix_cache(context, inputs)
    output["memory_layers"] = sum(map(recurrent, cache.layers))
    output["attention_layers"] = len(cache.layers) - output["memory_layers"]
    choices = 16 if output["memory_layers"] else 8
    base = last_logits(context, inputs, deepcopy(cache))
    for i, name in enumerate(names[1:], 1):
        current = context.extend((emb[i : i + 1], pos[:, :1]), [ids])
        if not torch.equal(current["inputs_embeds"][:, -1], inputs["inputs_embeds"][:, -1]):
            raise ValueError("Query mismatch")
        other = prefix_cache(context, current)
        untouched = last_logits(context, current, deepcopy(other))
        logits = torch.stack(
            [
                last_logits(context, inputs, exchange(cache, other, groups, m))
                for m in range(choices)
            ]
        )
        discrepancy = float(
            torch.maximum((logits[0] - untouched).abs().max(), (logits[-1] - base).abs().max())
        )
        if not torch.isfinite(logits).all() or not discrepancy <= 0.04:
            raise ValueError(f"Cache self-patch error {discrepancy}")
        output["views"][name] = dict(
            identity_max=discrepancy,
            log_odds=stop_odds(logits, context.eos).tolist(),
            greedy_stop=[j in context.eos for j in logits.argmax(-1).tolist()],
        )
    return output

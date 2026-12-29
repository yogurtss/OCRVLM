"""Measure both boundary queries on a fixed history in the original OCR image."""

from copy import deepcopy

import torch

from ..data.natural_edges import CONDITIONS
from .stop_probe import stop_odds, visual_rows
from .stop_routes import exchange, group_ids, last_logits, prefix_cache, recurrent


def token_odds(scores, tokens):
    """Log probability ratio of each annotated token to all other choices."""
    if scores.ndim != 2 or scores.size(0) != len(tokens):
        raise ValueError("Expected one distribution for each token")
    options = scores.float().clone()
    ids = torch.as_tensor(tokens, device=scores.device).view(-1, 1)
    chosen = options.gather(1, ids).flatten()
    options.scatter_(1, ids, -torch.inf)
    return chosen - options.logsumexp(-1)


def reference_scores(context, inputs, tokens):
    h = context.lm(**inputs, use_cache=False).last_hidden_state
    logits = context.head(h[0, -1 - len(tokens) :]).float()
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite reference logits")
    odds = token_odds(logits[:-1], tokens)
    return dict(
        start=float(odds[0]),
        interior=float(odds[1:].mean()) if len(tokens) > 1 else None,
        end=float(stop_odds(logits[-1], context.eos)),
        first_correct=int(logits[0].argmax()) == tokens[0],
        ends=int(logits[-1].argmax()) in context.eos,
    )


def prefix(inputs, length):
    return dict(
        inputs_embeds=inputs["inputs_embeds"][:, :length],
        position_ids=inputs["position_ids"][..., :length],
        attention_mask=inputs["attention_mask"][:, :length],
    )


def counterfactual(context, original, isolated, groups, target):
    """Preserve the query embedding. Exchange caches of all pre-query positions."""
    x, y = original["inputs_embeds"], isolated["inputs_embeds"]
    if x.size(1) != groups.numel() + 1 or not torch.equal(x[:, -1], y[:, -1]):
        raise ValueError("Invalid final query")
    old, new = prefix_cache(context, original), prefix_cache(context, isolated)
    memory = sum(map(recurrent, old.layers))
    before = last_logits(context, original, deepcopy(old))
    after = last_logits(context, isolated, deepcopy(new))
    values = {}
    logits = []
    present = (1 if (groups == 1).any() else 0) | (2 if (groups == 2).any() else 0)
    present |= (4 if (groups == 4).any() else 0) | (8 if memory else 0)
    for m in range(16 if memory else 8):
        # The start query has no answer history. Keep that group as an exact dummy.
        key = m & present
        if key not in values:
            values[key] = last_logits(context, original, exchange(new, old, groups, key))
        logits.append(values[key])
    error = max(float((before - logits[0]).abs().max()), float((after - logits[-1]).abs().max()))
    scores = torch.stack(logits)
    if not error <= 0.04 or not torch.isfinite(scores).all():
        raise ValueError(f"Invalid self-replacement or logits, error {error}")
    return dict(
        identity_max=error,
        memory_layers=memory,
        log_odds=stop_odds(scores, target).tolist(),
    )


@torch.inference_mode()
def measure(context, views, reference):
    ids = context.encode(reference)
    if not ids or context.tok.decode(ids, skip_special_tokens=True) != reference:
        return dict(excluded="encoding")
    batch = context.prepare(views, "text")
    emb, pos = context.visual(batch)
    grid = visual_rows(
        batch, context.model.config.image_token_id, context.proc.image_processor.merge_size, pos
    )
    prompt = emb.size(1)
    inputs = {
        name: context.extend((emb[i : i + 1], pos[:, :1]), [ids])
        for i, name in enumerate(CONDITIONS)
    }
    observed = {name: reference_scores(context, x, ids) for name, x in inputs.items()}
    a, b = inputs["original"], inputs["hide_both"]
    start = counterfactual(
        context, prefix(a, prompt), prefix(b, prompt), group_ids(grid, prompt - 1, 1), {ids[0]}
    )
    end = counterfactual(context, a, b, group_ids(grid, prompt, len(ids)), context.eos)
    return dict(
        observed=observed,
        start=start,
        end=end,
        tokens=len(ids),
        grid=list(grid.shape),
        prompt=prompt,
    )

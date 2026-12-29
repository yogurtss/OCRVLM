"""Recombine prefill caches, then decode every condition without an answer prefix."""

from __future__ import annotations

from copy import copy

import torch

from .stop_probe import visual_rows
from .stop_routes import prefix_cache, recurrent


def layout(has_memory):
    """Source indices refer to full, upper, lower, unrelated upper, unrelated lower."""
    rows = {"full": (0, 0, 0), "duplicate": (0, 0, 0)}
    for j, role in enumerate(("top", "bottom"), start=1):
        entries = dict(image=(j, 0, 0), prompt=(0, j, 0), isolated=(j, j, j))
        d = j + 2
        entries.update(donor_image=(d, 0, 0), donor_prompt=(0, d, 0))
        if has_memory:
            entries.update(
                memory=(0, 0, j),
                image_prompt=(j, j, 0),
                image_memory=(j, 0, j),
                non_image=(0, j, j),
                donor_memory=(0, 0, d),
                donor_non_image=(0, d, d),
            )
        rows.update({role + "." + key: selection for key, selection in entries.items()})
    return rows


def mix(cache, image_tokens, sources):
    """Batched gathers on three independent axes of intervention. Do not share mutable states."""
    if sources.ndim != 2 or sources.shape[1] != 3 or image_tokens.ndim != 1:
        raise ValueError("Expected [conditions,3] sources and a common visual mask")
    i, p, r = sources.unbind(1)
    which = image_tokens.view(1, 1, -1, 1)
    result = copy(cache)
    result.layers = []
    if not cache.layers:
        raise ValueError("Empty prompt cache")
    for layer in cache.layers:
        dest = copy(layer)
        if recurrent(layer):
            for name in ("conv_states", "recurrent_states"):
                current = getattr(layer, name)
                if not current or any(not torch.is_tensor(t) for t in current.values()):
                    raise ValueError("Missing linear attention state")
                setattr(dest, name, {k: t.index_select(0, r) for k, t in current.items()})
            dest.has_previous_state = copy(layer.has_previous_state)
        else:
            for name in ("keys", "values"):
                current = getattr(layer, name)
                if current.ndim != 4 or current.shape[2] != len(image_tokens):
                    raise ValueError("Unexpected full-attention axes")
                x = torch.where(which, current.index_select(0, i), current.index_select(0, p))
                setattr(dest, name, x)
        result.layers.append(dest)
    return result


def identity_error(cache, visual, count):
    ids = torch.arange(count, device=visual.device).view(-1, 1).expand(-1, 3)
    same = mix(cache, visual, ids)
    errors = []
    for a, b in zip(cache.layers, same.layers, strict=True):
        if recurrent(a):
            for name in ("conv_states", "recurrent_states"):
                for key, value in getattr(a, name).items():
                    errors.append((value.float() - getattr(b, name)[key]).abs().amax())
        else:
            for name in ("keys", "values"):
                errors.append((getattr(a, name).float() - getattr(b, name)).abs().amax())
    return float(torch.stack(errors).max())


def greedy(context, query, pos, mask, cache, limit):
    """Use the original final template token as the first query, with identical positions."""
    ids = []
    eos = torch.tensor(sorted(context.eos), device=query.device)
    alive = torch.ones(len(query), dtype=torch.bool, device=query.device)
    duplicate_error = None
    for step in range(limit):
        result = context.lm(
            inputs_embeds=query,
            position_ids=pos + step,
            attention_mask=mask,
            past_key_values=cache,
            use_cache=True,
        )
        logits = context.head(result.last_hidden_state[:, -1]).float()
        if step == 0:
            duplicate_error = float((logits[0] - logits[1]).abs().amax())
        token = logits.argmax(-1)
        if not torch.isfinite(logits.gather(1, token[:, None])).all():
            raise ValueError("Nonfinite generated maximum")
        ids.append(token)
        alive &= ~torch.isin(token, eos)
        if not alive.any():
            break
        cache = result.past_key_values
        query = context.lm.embed_tokens(torch.where(alive, token, eos[0])[:, None])
        mask = torch.cat((mask, mask.new_ones(len(mask), 1)), 1)
    records = []
    for seq in torch.stack(ids, dim=1).tolist():
        n = next((k for k, item in enumerate(seq) if item in context.eos), len(seq))
        records.append(
            dict(
                pred=context.proc.decode(seq[:n], skip_special_tokens=True),
                ids=seq[:n],
                truncated=n == limit,
            )
        )
    return records, duplicate_error


@torch.inference_mode()
def generate(context, images, limit=160):
    if len(images) != 5 or limit <= 0:
        raise ValueError("Five matched views and a positive budget are required")
    batch = context.prepare(images, "text")
    emb, pos = context.visual(batch)
    token_id = context.model.config.image_token_id
    grid = visual_rows(batch, token_id, context.proc.image_processor.merge_size, pos)
    if int(grid.max()) >= emb.size(1) - 1:
        raise ValueError("Missing template query")
    visual = batch["input_ids"][0, :-1] == token_id
    if not torch.equal(emb[:, -1], emb[:1, -1].expand_as(emb[:, -1])):
        raise ValueError("Template query changed")
    inputs = dict(inputs_embeds=emb, position_ids=pos, attention_mask=batch["attention_mask"])
    cache = prefix_cache(context, inputs)
    assignments = layout(any(recurrent(layer) for layer in cache.layers))
    n = len(assignments)
    identity = identity_error(cache, visual, len(emb))
    if identity != 0:
        raise ValueError(f"Self replacement changed the cache by {identity}")
    combined = mix(cache, visual, torch.tensor(list(assignments.values()), device=emb.device))
    outputs, duplicate = greedy(
        context,
        emb[:1, -1:].expand(n, -1, -1).contiguous(),
        pos[:, :1, -1:].expand(-1, n, -1).contiguous(),
        batch["attention_mask"][:1].expand(n, -1).contiguous(),
        combined,
        limit,
    )
    return dict(
        grid=list(grid.shape),
        identity=identity,
        duplicate=duplicate,
        predictions=dict(zip(assignments, outputs, strict=True)),
    )

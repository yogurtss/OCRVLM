"""Patch projected visual inputs, leaving prompt text, positions and decoder weights fixed."""

from __future__ import annotations

import math

import torch


def visual_rows(batch, token_id, merge, positions):
    """Validate both processor grid and decoder spatial coordinates before any edit."""
    grid = batch["image_grid_thw"]
    if not torch.equal(grid, grid[:1].expand_as(grid)):
        raise ValueError("Unequal grids")
    frames, h, w = grid[0].tolist()
    if frames != 1 or not merge or h % merge or w % merge:
        raise ValueError("Need one image with a complete visual grid")
    h, w = h // merge, w // merge
    ids = batch["input_ids"]
    if not torch.equal(ids, ids[:1].expand_as(ids)):
        raise ValueError("Prompts differ")
    index = (ids[0] == token_id).nonzero().flatten()
    if len(index) != h * w or h < 2:
        raise ValueError("Visual token count mismatch")
    if positions.ndim != 3 or positions.shape[0] < 3 or positions.shape[1:] != ids.shape:
        raise ValueError("Expected native multimodal position IDs")
    if not torch.equal(positions, positions[:, :1].expand_as(positions)):
        raise ValueError("Positions differ")
    coord = positions[-2:, 0, index].reshape(2, h, w)
    expected = torch.stack(
        torch.meshgrid(
            torch.arange(h, device=ids.device), torch.arange(w, device=ids.device), indexing="ij"
        )
    )
    if not torch.equal(coord - coord[:, :1, :1], expected):
        raise ValueError("Visual position IDs do not follow row-major order")
    return index.view(h, w)


def stop_odds(logits, eos):
    """Natural log odds of terminating at the next position against all other tokens."""
    if not eos:
        raise ValueError("Expected at least one stop token")
    values = logits.float()
    keep = torch.ones(values.size(-1), dtype=torch.bool, device=values.device)
    keep[sorted(eos)] = False
    return values[..., ~keep].logsumexp(-1) - values[..., keep].logsumexp(-1)


def replace_sites(recipient, donor, indices):
    updated = recipient.clone()
    updated[indices] = donor[indices]
    return updated


def matched_sites(recipient, donor, indices, budget):
    """Shrink the larger patch to the smaller Frobenius norm without extrapolating."""
    result = recipient.clone()
    delta = donor[indices].float() - recipient[indices].float()
    scale = min(1.0, budget / max(float(delta.norm()), 1e-12))
    result[indices] = (recipient[indices].float() + scale * delta).to(recipient.dtype)
    return result


@torch.inference_mode()
def intervene(context, batch, ids, source, affected_fraction):
    """Clean -> clipped and clipped -> clean with equal-count opposite-row controls."""
    visual, pos = context.visual(batch)
    grid = visual_rows(
        batch,
        context.model.config.image_token_id,
        context.proc.image_processor.merge_size,
        pos,
    )
    h = len(grid)
    count = min(h // 2, math.ceil(h * affected_fraction))
    if count <= 0:
        raise ValueError("No affected rows")
    regions = {"bottom": grid[-count:].flatten(), "top": grid[:count].flatten()}
    extras, names, norms = [], [], {}
    for name, sites in regions.items():
        delta = visual[0, sites].float() - visual[source, sites].float()
        norms[name] = float(delta.norm())
    lengths = {}
    for name, sites in regions.items():
        for prefix, dst, src in (("restore", source, 0), ("inject", 0, source)):
            extras.append(replace_sites(visual[dst], visual[src], sites))
            names.append(f"{prefix}_{name}")
            edit = matched_sites(visual[dst], visual[src], sites, min(norms.values()))
            extras.append(edit)
            names.append(f"{prefix}_matched_{name}")
            lengths[names[-1]] = float((edit.float() - visual[dst].float()).norm())
    extras.append(replace_sites(visual[source], visual[source], regions["bottom"]))
    names.append("identity")
    expanded = torch.cat((visual, torch.stack(extras)))
    if not torch.equal(expanded[-1], expanded[source]):
        raise ValueError("Identity patch changed input embeddings")
    locations = pos[:, :1].expand(-1, len(expanded), -1)
    # Use the same batch slot for every contrast. Even identical BF16 inputs
    # at different offsets in a single large CPU batch can give different logits.
    scores = []
    for i in range(len(expanded)):
        view = (expanded[i : i + 1], locations[:, i : i + 1])
        inputs = context.extend(view, [ids])
        state = context.lm(**inputs, use_cache=False).last_hidden_state[:, -1]
        scores.append(context.head(state).float())
    logits = torch.cat(scores)
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite stopping logits")
    identity_error = float((logits[source] - logits[-1]).abs().max())
    if identity_error > 0.04:
        raise ValueError(f"Identity patch changed logits by {identity_error}")
    odds = stop_odds(logits, context.eos).tolist()
    return dict(
        odds=odds[: len(visual)],
        patches=dict(zip(names, odds[len(visual) :], strict=True)),
        rows=h,
        columns=grid.shape[1],
        replaced_rows=count,
        norm=norms,
        matched_norm=lengths,
        identity_max=identity_error,
        clean_predicts_stop=int(logits[0].argmax()) in context.eos,
    )

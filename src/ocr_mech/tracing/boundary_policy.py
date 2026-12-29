"""Intervene only on opening IDs and the decision to end a transcription."""

from __future__ import annotations

import torch

from .free_routes import identity_error, mix
from .stop_probe import visual_rows
from .stop_routes import prefix_cache


# Each trajectory has its own history. View IDs follow data.natural_edges.conditions.
# (starting view, remaining view, number of opening IDs, early stop view)
TRAJECTORIES = dict(
    original=(0, 0, 0, 3),
    repeat=(0, 0, 0, None),
    isolated=(3, 3, 0, None),
    hide_top=(1, 1, 0, None),
    hide_bottom=(2, 2, 0, None),
    first=(3, 0, 1, 3),
    three=(3, 0, 3, 3),
    late=(0, 3, 1, None),
    top=(1, 0, 1, 2),
    bottom=(2, 0, 1, 1),
)
TRIM = dict(
    original="stop", first="first_stop", three="three_stop",
    top="top_bottom", bottom="bottom_top",
)


def layout():
    """Repeat a prefill only when the active trajectories can have different histories."""
    views, owners, starts, later, switch, watchers = [], [], [], [], [], []
    for i, (a, b, n, c) in enumerate(TRAJECTORIES.values()):
        row = {}
        for v in (a, b, c):
            if v is not None and v not in row:
                row[v] = len(views)
                views.append(v)
                owners.append(i)
        starts.append(row[a])
        later.append(row[b])
        switch.append(n)
        watchers.append(row[c] if c is not None else row[b])
    return views, owners, starts, later, switch, watchers


def replay(proc, eos, selected, watched, limit):
    """A veto ends the answer before the current lexical ID. Never lengthen a response."""
    outputs = {}
    if limit <= 0 or len(selected) != len(watched) or len(selected) != len(TRAJECTORIES):
        raise ValueError("Expected a matching set of trajectories")
    for name, sequence, auxiliary in zip(TRAJECTORIES, selected, watched, strict=True):
        if not 0 < len(sequence) == len(auxiliary) <= limit:
            raise ValueError("Invalid trace length")
        n = next((i for i, token in enumerate(sequence) if token in eos), len(sequence))
        if n == len(sequence) and n != limit:
            raise ValueError("Trace ended before EOS")

        def record(length):
            ids = sequence[:length]
            return dict(
                pred=proc.decode(ids, skip_special_tokens=True), ids=ids,
                truncated=length == limit,
            )

        outputs[name] = record(n)
        if name in TRIM:
            start = TRAJECTORIES[name][2]
            stop = next((i for i in range(start, n) if auxiliary[i] in eos), n)
            outputs[TRIM[name]] = record(stop)
    return outputs


@torch.inference_mode()
def generate(ctx, views, *, limit=160):
    """Produce one free response per policy, synchronizing only within each policy."""
    if len(views) != 4 or limit <= 0:
        raise ValueError("Need four views and a positive horizon")
    batch = ctx.prepare(views, "text")
    emb, pos = ctx.visual(batch)
    marker = ctx.model.config.image_token_id
    grid = visual_rows(batch, marker, ctx.proc.image_processor.merge_size, pos)
    if int(grid.max()) >= emb.size(1) - 1:
        raise ValueError("Missing final template query")
    if not torch.equal(emb[:, -1], emb[:1, -1].expand_as(emb[:, -1])):
        raise ValueError("Final queries differ")
    vision = batch["input_ids"][0, :-1] == marker
    mask = batch["attention_mask"]
    cache = prefix_cache(ctx, dict(inputs_embeds=emb, position_ids=pos, attention_mask=mask))
    error = identity_error(cache, vision, 4)
    if error != 0:
        raise ValueError("Self copy did not preserve the prefill")
    sources, owners, starts, later, change, watchers = [
        torch.tensor(a, device=emb.device) for a in layout()
    ]
    n = len(sources)
    cache = mix(cache, vision, sources[:, None].expand(-1, 3))
    eos = torch.tensor(sorted(ctx.eos), device=emb.device)
    mask = mask[:1].expand(n, -1).contiguous()
    query = emb[:1, -1:].expand(n, -1, -1).contiguous()
    positions = pos[:, :1, -1:].expand(-1, n, -1).contiguous()
    alive = torch.ones(len(starts), dtype=torch.bool, device=emb.device)
    selected, observed = [], []
    for j in range(limit):
        out = ctx.lm(
            inputs_embeds=query, position_ids=positions + j, attention_mask=mask,
            past_key_values=cache, use_cache=True,
        )
        scores = ctx.head(out.last_hidden_state[:, -1]).float()
        if j == 0:
            duplicate = float((scores[starts[0]] - scores[starts[1]]).abs().amax())
        values, ids = scores.max(-1)
        if not torch.isfinite(values).all():
            raise ValueError("Nonfinite winner")
        choice = ids[torch.where(j < change, starts, later)]
        selected.append(choice)
        observed.append(ids[watchers])
        alive &= ~torch.isin(choice, eos)
        if not alive.any():
            break
        cache = out.past_key_values
        # Both views consume the ID chosen by the same policy, even if they disagreed.
        history = torch.where(alive, choice, eos[0])
        query = ctx.lm.embed_tokens(history[owners, None])
        mask = torch.cat((mask, mask.new_ones(n, 1)), 1)
    responses = replay(
        ctx.proc, ctx.eos, torch.stack(selected, 1).tolist(), torch.stack(observed, 1).tolist(), limit
    )
    return dict(
        identity=error, duplicate=duplicate, grid=list(grid.shape),
        repeated=responses["original"] == responses.pop("repeat"), readings=responses,
    )

"""Propose short, rejoined alternatives and locate each disputed span without labels."""

from __future__ import annotations

import math

import torch

from ..tracing import line_cursor
from .focus_replay import rejoin
from .prefix_mass import common_length, event, likelihoods
from .span_fusion import content_mask, spans


def candidates(ctx, hidden, ids, cutoff=0.015, sites=4):
    """Find likely alternatives to actual generated IDs. Retain the original predictions."""
    if len(ids) != len(hidden) or not 0 < cutoff < 1 or sites <= 0:
        raise ValueError("Expected one hidden state per generated ID")
    choices = []
    drift = 0
    for start in range(0, len(ids), 32):
        lp = ctx.head(hidden[start:start + 32]).float().log_softmax(-1)
        taken = torch.tensor(ids[start:start + len(lp)], device=hidden.device)
        original = lp.gather(1, taken[:, None])
        drift += int((lp.argmax(-1) != taken).sum())
        lp.scatter_(1, taken[:, None], -torch.inf)
        values, tokens = lp.topk(2, dim=-1)
        gaps = values - original
        for j, rank in (values >= math.log(cutoff)).nonzero().tolist():
            choices.append(dict(
                lp=float(values[j, rank]), step=start + j, token=int(tokens[j, rank]),
                margin=float(gaps[j, rank]), rank=rank + 1,
            ))
    choices.sort(key=lambda x: -x["lp"])
    return choices[:sites], drift


def complete(ctx, visual, ids, options, length=8):
    """Right padding is after every query. Independent rows also work for recurrent layers."""
    if not options or length < 1:
        raise ValueError("Empty alternative set")
    start = [o["step"] for o in options]
    paths = [[o["token"]] for o in options]
    emb = visual[0]
    if len(emb) != 1 or min(start) < 0 or max(start) >= len(ids):
        raise ValueError("Expected one prompt and in-range queries")
    row = torch.arange(len(start), device=emb.device)
    col = torch.tensor(start, device=emb.device) + emb.shape[1]
    for k in range(length - 1):
        batch = [
            ids[:s] + tail + [min(ctx.eos)] * (max(start) - s)
            for s, tail in zip(start, paths, strict=True)
        ]
        state = ctx.lm(**ctx.extend(visual, batch), use_cache=False).last_hidden_state
        next_ids = ctx.head(state[row, col + k]).float().argmax(-1)
        for seq, tok in zip(paths, next_ids.tolist(), strict=True):
            seq.append(tok)
    return paths


def single_fragment(base, other):
    if not other or "�" in other or other == base:
        return None
    parts = spans(base, other)
    if len(parts) != 1 or not content_mask(base, other, parts):
        return None
    a, b, c, d = parts[0]
    if max(b - a, d - c) > 3:
        return None
    return a, b, c, d


def alternatives(ctx, base, ids, options, tails):
    original = ctx.encode(base)
    seen = {base}
    reserved = set(ctx.tok.all_special_ids) | ctx.eos
    out = []
    for proposal, path in zip(options, tails, strict=True):
        start = proposal["step"]
        # Any legal end is an anchor. Do not decode beyond the earliest one.
        eos = ctx.tok.eos_token_id
        normalized = [eos if x in ctx.eos else x for x in path]
        suffix = rejoin(ids[start:], normalized, eos)
        if suffix is None:
            continue
        branch = ids[:start] + suffix
        if len(branch) >= 128 or reserved.intersection(branch):
            continue
        text = ctx.tok.decode(branch, skip_special_tokens=True)
        if text in seen:
            continue
        span = single_fragment(base, text)
        if span is None:
            continue
        candidate = ctx.encode(text)
        if (
            len(candidate) >= 128 or candidate == original
            or ctx.tok.decode(candidate, skip_special_tokens=True) != text
            or ctx.tok.decode(original, skip_special_tokens=True) != base
        ):
            continue
        seen.add(text)
        out.append(dict(**proposal, pred=text, span=span))
    return out


def full_scores(ctx, visual, paths):
    """Full native sequence scores through EOS, including any legal stop alternatives."""
    size = max(map(len, paths))
    pad = [p + [min(ctx.eos)] * (size - len(p)) for p in paths]
    state = ctx.lm(**ctx.extend(visual, pad), use_cache=False).last_hidden_state[:, -size - 1:]
    values = []
    for seq, hidden in zip(paths, state, strict=True):
        labels = torch.tensor(seq, device=hidden.device)
        terms = []
        for i in range(0, len(seq), 24):
            lp = ctx.head(hidden[i:min(i + 24, len(seq))]).float().log_softmax(-1)
            terms.append(lp.gather(1, labels[i:i + 24, None]).flatten())
        end = ctx.head(hidden[len(seq)]).float().log_softmax(-1)[sorted(ctx.eos)].logsumexp(-1)
        values.append(torch.cat([*terms, end.view(1)]).sum())
    if not torch.isfinite(torch.stack(values)).all():
        raise ValueError("Expected finite full scores")
    return torch.stack(values).tolist()


def score(ctx, index, visual, base, proposals):
    paths = [ctx.encode(s) for s in (base, *(q["pred"] for q in proposals))]
    full = full_scores(ctx, visual, paths)
    requests = {}
    for i, q in enumerate(proposals):
        left, right, start, end = q["span"]
        other = q["pred"]
        p = common_length(paths[0], paths[i + 1])
        prefix = tuple(paths[0][:p])
        first = common_length(base, other) + 1
        a = event(index, prefix, base, max(first, right + 1))
        b = event(index, prefix, other, max(first, end + 1))
        if a and b:
            requests[i, "a"], requests[i, "b"] = a, b
        q["full"] = full[i + 1] - full[0]
        q["cover"] = None
    values = likelihoods(ctx, visual, requests) if requests else {}
    for i, q in enumerate(proposals):
        if (i, "a") in values:
            q["cover"] = float(values[i, "b"]) - float(values[i, "a"])


@torch.inference_mode()
def propose(ctx, index, image, base, ids, truncated):
    if (
        not ids or not base or truncated or len(ids) >= 128 or len(base) > 128
        or "�" in base or ctx.eos.intersection(ids)
        or ctx.tok.decode(ids, skip_special_tokens=True) != base
    ):
        return dict(skipped=True, proposals=[])
    batch = ctx.prepare([image], "text")
    visual = ctx.visual(batch)
    grid = line_cursor.visual_grid(ctx, batch, visual[1])
    tokens = torch.arange(len(ids), device=grid.device) + visual[0].shape[1] - 1
    with line_cursor.attentions(ctx.lm.layers) as records:
        output = ctx.lm(**ctx.extend(visual, [ids]), use_cache=False)
    options, drift = candidates(ctx, output.last_hidden_state[0, tokens], ids)
    result = dict(skipped=False, searched=len(options), drift=drift, proposals=[])
    if not options:
        return result
    tails = complete(ctx, visual, ids, options)
    variants = alternatives(ctx, base, ids, options, tails)
    if not variants:
        return result
    score(ctx, index, visual, base, variants)
    weights, heads = line_cursor.columns(records, grid, tokens)
    aligned = line_cursor.aligned_queries(ctx.tok, ids, base)
    coordinates = {}
    for q in variants:
        pair = q["span"][:2]
        if pair not in coordinates:
            coordinates[pair] = line_cursor.points(
                ctx, visual, grid, weights, heads, aligned, base, *pair
            )
        q.update(coordinates[pair])
    return dict(result, proposals=variants)

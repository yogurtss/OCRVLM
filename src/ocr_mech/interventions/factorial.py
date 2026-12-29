"""Counterfactual edit selection with a shared-prefix, tree-masked continuation pass.

Batch rows are full, history-restricted, visually smoothed, both. This tests
conditional model responses. No row represents the true language marginal.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from .view_replay import Reading, alternatives, safe_output


@dataclass(frozen=True)
class FactorialConfig:
    cut_ratio: float = 2 / 3
    window: int = 4
    horizon: int = 6
    max_sites: int = 6
    min_prob: float = 0.005
    margin: float = 0.5
    clip: float = 5.0
    units: bool = False
    selector: str = "conditional"

    def __post_init__(self):
        if not 0 <= self.cut_ratio < 1 or not 0 < self.min_prob < 1:
            raise ValueError("Invalid cutoff or proposal floor")
        if min(self.window, self.horizon, self.max_sites) < 1 or self.clip < 0:
            raise ValueError("Invalid replay budget")


def select_edit(edits, cfg, mode="conditional"):
    """Decompose the total effect under each intervention on the same candidates."""
    best, threshold = None, cfg.margin
    for edit in edits:
        b, h, d, hd = edit["effects"]
        history = h - b
        visual = h - hd
        if mode == "likelihood":
            gain = b
        elif mode == "history":
            gain = h
        elif mode == "visual":
            gain = b + min(cfg.clip, b - d)
        elif mode == "additive":
            gain = b + min(cfg.clip, history + b - d)
        elif mode == "interaction":
            gain = b + min(cfg.clip, history - (hd - d))
        elif mode == "anchored":
            # Candidate beats the original with limited history. Its advantage
            # must also decrease on a low-detail image with identical positions.
            gain = min(h, visual, b + cfg.clip)
        elif mode == "conditional":
            # Credit is bounded by both history relief and visual dependence in
            # the relieved state. A useful prior alone must not license a change.
            if min(history, visual) <= 0:
                continue
            gain = b + min(cfg.clip, history, visual)
        else:
            raise ValueError(mode)
        if gain > threshold:
            best, threshold = edit, gain
    return best


def branch_visibility(prompt, draft, offsets, branch):
    forks, owners = branch
    keys = torch.arange(prompt + draft, device=offsets.device)
    visible = keys[None, :] < prompt + forks[:, None]
    own = (owners[:, None] == owners[None, :]) & (offsets[:, None] >= offsets[None, :])
    return torch.cat((visible, own), dim=1), keys


def masks(prompt, draft, offsets, branch, window, dtype):
    """Build causal masks using logical token positions, independent of storage order.

    During the second pass, keys consist of the full cached draft followed by
    the packed alternatives. A branch may see only its own causal ancestors
    and the original prefix strictly before its divergence.
    """
    device = offsets.device
    n = offsets.numel()
    if branch is None:
        k = torch.arange(n, device=device)
        visible = k[None, :] <= offsets[:, None]
        age = offsets[:, None] - k[None, :]
        distant = (k[None, :] >= prompt) & (age >= window)
    else:
        visible, k = branch_visibility(prompt, draft, offsets, branch)
        keys = torch.cat((k, offsets))
        distant = (keys[None, :] >= prompt) & (offsets[:, None] - keys[None, :] >= window)
    limited = visible & ~distant

    def bias(allow):
        return torch.zeros_like(allow, dtype=dtype).masked_fill_(~allow, torch.finfo(dtype).min)

    full = bias(visible)
    late = bias(limited)
    return full[None, None], torch.stack([full, late, full, late])[:, None]


@contextmanager
def limit_history(layers, start, mask):
    def override(_module, args, kwargs):
        return args, dict(kwargs, attention_mask=mask)

    hooks = []
    try:
        for layer in layers[start:]:
            hooks.append(layer.register_forward_pre_hook(override, with_kwargs=True))
        yield
    finally:
        for hook in hooks:
            hook.remove()


def run_pass(reading, inputs, pos, offsets, draft, cfg, *, cache=None, branch=None):
    lm = reading.lm
    if cfg is None:
        # Four physical views with ordinary history. Keep the same tree layout
        # for verification, but do not modify the attention of any layer.
        if branch is None:
            attention = inputs.new_ones(inputs.shape[:2], dtype=torch.long)
        else:
            allow, _ = branch_visibility(reading.emb.shape[1], draft, offsets, branch)
            attention = inputs.new_zeros(allow.shape).masked_fill_(
                ~allow, torch.finfo(inputs.dtype).min
            )[None, None]
        return lm(
            inputs_embeds=inputs,
            position_ids=pos,
            attention_mask=attention,
            past_key_values=cache,
            use_cache=True,
        )
    cut = min(len(lm.layers) - 1, round(len(lm.layers) * cfg.cut_ratio))
    full, late = masks(reading.emb.shape[1], draft, offsets, branch, cfg.window, inputs.dtype)
    with limit_history(lm.layers, cut, late):
        return lm(
            inputs_embeds=inputs,
            position_ids=pos,
            attention_mask=full,
            past_key_values=cache,
            use_cache=True,
        )


def scan(head, hidden, labels, cfg):
    """Gather only the reference and top two plausible alternative tokens per site."""
    scores, choices, alternatives_lp = [], [], []
    for k in range(0, labels.numel(), 48):
        h = hidden[:, k : k + 48]
        target = labels[k : k + 48]
        lp = head(h).float().log_softmax(-1)
        scores.append(lp.gather(2, target[None, :, None].expand(4, -1, 1)).squeeze(-1))
        lp[0].scatter_(1, target[:, None], -torch.inf)
        _vals, ids = lp[0].topk(2)
        choices.append(ids)
        alternatives_lp.append(lp.gather(2, ids[None].expand(4, -1, -1)))
    ref = torch.cat(scores, 1)
    ids = torch.cat(choices)
    alt = torch.cat(alternatives_lp, 1)
    # Last position predicts EOS. Do not extend a completed sequence.
    feasible = (alt[0, :-1] >= math.log(cfg.min_prob)).nonzero()
    return ref, ids, alt, feasible


def make_branches(adapter, ids, base, task, limit, cfg, choices, gaps, feasible):
    # Rank proposal sites without ground truth, before comparing continuations.
    special = set(adapter.tok.all_special_ids)
    ranked = []
    for i, k in feasible.tolist():
        token = int(choices[i, k])
        if token in special or ids[i] in special:
            continue
        b, h, d, hd = gaps[:, i, k].tolist()
        ranked.append((b + min(cfg.clip, max(0, h - b, b - d, h - hd)), i, k, token))
    if cfg.units:
        from .anchored import proposals

        return proposals(adapter, ids, base, task, limit, cfg, sorted(ranked, reverse=True))
    branches = []
    for _, i, k, token in sorted(ranked, reverse=True)[: cfg.max_sites]:
        end = min(i + 1 + cfg.horizon, len(ids) + 1)
        for op, patch in alternatives(ids, i, token):
            updated = ids[:i] + patch + ids[i + 1 :]
            if len(updated) >= limit:
                continue
            pred = adapter.processor.decode(updated, skip_special_tokens=True)
            if not safe_output(task, base, pred):
                continue
            tail = patch + (ids + [adapter.tok.eos_token_id])[i + 1 : end]
            branches.append((i, k, end, tail, op, pred, len(updated)))
    return branches


def packed_scores(view, cache, branches, draft_len, cfg):
    """Pay the prompt/draft cost once. All edits and all four conditions share one call."""
    inputs, labels, forks, owners, positions = [], [], [], [], []
    for number, (i, _, _, tail, *_) in enumerate(branches):
        inputs.extend(tail[:-1])
        labels.extend(tail[1:])
        forks.extend([i] * (len(tail) - 1))
        owners.extend([number] * (len(tail) - 1))
        positions.extend(range(i, i + len(tail) - 1))
    device = view.emb.device
    total = torch.zeros((4, len(branches)), device=device)
    if not inputs:
        return total
    x, y, f, owner, offsets = [
        torch.tensor(a, device=device) for a in (inputs, labels, forks, owners, positions)
    ]
    emb = view.lm.embed_tokens(x)[None].expand(4, -1, -1)
    pos = view.pos[..., -1:] + offsets + 1
    result = run_pass(
        view,
        emb,
        torch.cat([pos] * 4, dim=-2),
        offsets + view.emb.size(1),
        draft_len,
        cfg,
        cache=cache,
        branch=(f, owner),
    )
    for k in range(0, len(inputs), 48):
        lp = view.head(result.last_hidden_state[:, k : k + 48]).float().log_softmax(-1)
        values = lp.gather(2, y[None, k : k + 48, None].expand(4, -1, 1)).squeeze(-1)
        total.index_add_(1, owner[k : k + 48], values)
    return total


@torch.inference_mode()
def factorial_replay(adapter, batch, task, cached, limit, cfg):
    """Score interventions on the frozen model's own baseline, with no reference labels."""
    ids, base = cached.get("token_ids"), cached["pred"]
    if ids is None:
        raise ValueError("Use a fresh baseline with token_ids for factorial replay")
    stats = dict(triggers=0, edits=[], sites=0, replay_calls=0)
    if not ids or cached["at_limit"]:
        return base, len(ids), stats
    if cfg.units:
        # Score both sides of a decoded-string edit using the same BPE convention.
        ids = adapter.tok.encode(base, add_special_tokens=False)
        if (
            not ids
            or len(ids) >= limit
            or adapter.tok.decode(ids, skip_special_tokens=True) != base
        ):
            return base, cached["n_tokens"], dict(stats, reason="tokenization")
    view = Reading(adapter, batch)
    blurred = view.smoothed().emb
    device = view.emb.device
    draft = torch.tensor(ids + [adapter.tok.eos_token_id], device=device)
    prompt = torch.cat([view.emb, view.emb, blurred, blurred])
    suffix = view.lm.embed_tokens(draft[:-1])[None].expand(4, -1, -1)
    inputs = torch.cat((prompt, suffix), dim=1)
    offsets = torch.arange(inputs.shape[1], device=device)
    pos = torch.cat(
        (view.pos, view.pos[..., -1:] + torch.arange(1, len(ids) + 1, device=device)), dim=-1
    )
    out = run_pass(view, inputs, torch.cat([pos] * 4, dim=-2), offsets, len(ids), cfg)
    ref, choices, alt, feasible = scan(
        view.head, out.last_hidden_state[:, prompt.size(1) - 1 :], draft, cfg
    )
    stats.update(sites=len(feasible), replay_calls=1)
    if not len(feasible) and not cfg.units:
        return base, cached["n_tokens"], stats
    gaps = alt - ref[:, :, None]
    branches = make_branches(
        adapter, ids, base, task, limit, cfg, choices.cpu(), gaps.cpu(), feasible
    )
    if not branches:
        return base, cached["n_tokens"], stats
    if cfg.units:
        # A complete unit need not start with either of the top two alternatives.
        indices = torch.tensor([r[0] for r in branches], device=device)
        tokens = torch.tensor([r[3][0] for r in branches], device=device)
        hidden = out.last_hidden_state[:, prompt.size(1) - 1 + indices]
        scores = view.head(hidden).float().log_softmax(-1)
        starts = scores.gather(2, tokens[None, :, None].expand(4, -1, 1)).squeeze(-1)
        del scores
    values = packed_scores(view, out.past_key_values, branches, len(ids), cfg)
    stats.update(replay_calls=2, branch_tokens=sum(len(r[3]) - 1 for r in branches))
    for col, (i, k, end, _tail, op, pred, n) in enumerate(branches):
        first = starts[:, col] if cfg.units else alt[:, i, k]
        gain = first + values[:, col] - ref[:, i:end].sum(dim=1)
        stats["edits"].append(
            dict(
                pos=i,
                op=op,
                effects=gain.tolist(),
                first=(first - ref[:, i]).tolist(),
                pred=pred,
                n_tokens=n,
            )
        )
    selected = select_edit(stats["edits"], cfg, cfg.selector)
    if selected is None:
        return base, cached["n_tokens"], stats
    stats["triggers"] = 1
    return selected["pred"], selected["n_tokens"], stats

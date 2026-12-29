"""Select a path through the proposed words. Each search starts with a single greedy draft."""

from __future__ import annotations

from math import log, log1p

from . import ink_candidates as candidates
from . import word_branches as branches

STATIC = ("path", "ink", "strokes", "pool")
REPLAY = ("lm", "bonus", "local", "distant", "no_mask", "guided")


def margin(edit, scores, mode):
    """Positive means take the alternative. There is no token-level length averaging."""
    if mode not in REPLAY:
        raise ValueError(f"Unknown branch rule {mode}")
    if "skipped" in scores:
        return None
    gap = scores["native"]
    if mode == "lm":
        return gap
    if mode == "bonus":
        return gap + 8
    local = min(gap, scores["away"]) - scores["blank"]
    if mode == "local":
        return local
    if scores["ranks"][1] > 32 or edit["beta"] <= 0:
        return None
    # Match the gate, image proposal, path budget and prior weight across controls.
    if mode == "distant":
        local = gap - scores["away"]
    if mode == "no_mask":
        local = 0.0
    return local + 0.2 * gap + 2 * log1p(candidates.strength(edit)) - log(2)


def accepts(edit, scores, mode="guided"):
    value = margin(edit, scores, mode)
    return value is not None and value > 0


def finish(ctx, source, edits, limit):
    pred = candidates.apply(source, edits)
    if edits:
        ids = branches.enc(ctx, pred)
        if not ids or len(ids) >= limit:
            return {"pred": source, "edits": [], "refused": True}
    return {"pred": pred, "edits": edits, "refused": False}


def search(ctx, image, draft, observation, limit=512, mode="guided", *, replay=None):
    """Constrained second pass. In sequential mode each accepted word updates the prefix."""
    text = draft["pred"]
    if mode not in (*STATIC, *REPLAY, "sequential"):
        raise ValueError("Unknown visual decoder")
    if draft["truncated"] or not text or "\ufffd" in text:
        return {"pred": text, "edits": [], "refused": True, "scores": []}
    if mode in STATIC:
        edits = candidates.choose(observation, mode)
        return dict(finish(ctx, text, edits, limit), scores=[])

    sequential = mode == "sequential"
    rule = "guided" if sequential else mode
    pool = candidates.choose(observation, "pool")
    candidates.apply(text, pool)
    chosen, trace = [], []
    for edit in pool:
        i = edit["start"]
        history = text[:i]
        if sequential and chosen:
            history = candidates.apply(history, chosen)
        tail = text[i + len(edit["old"]) :]
        if replay is None:
            scores = branches.compare(ctx, image, history, edit, tail, limit)
        else:
            scores = replay(history, edit, tail)
        decision = accepts(edit, scores, rule)
        trace.append(
            {
                "start": i,
                "old": edit["old"],
                "new": edit["new"],
                "accepted": decision,
                "scores": scores,
            }
        )
        if decision:
            chosen.append(edit)
    return dict(finish(ctx, text, chosen, limit), scores=trace)


def extend_support(source, support, edits):
    """Keep the earlier equal-length repairs. Do not stack two changes in one word."""
    if len(source) != len(support):
        raise ValueError("Expected a substitution-only previous pass")
    candidates.apply(source, edits)
    return [e for e in edits if support[e["start"] : e["start"] + len(e["old"])] == e["old"]]

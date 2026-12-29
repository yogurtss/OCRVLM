"""Selective, frozen OCR edits. Keep the baseline unless one complete edit passes.

Only the image, task, generation budget and original decode enter this interface.
All hypotheses compete with the unchanged sequence. Never extend a modified
prefix by free-running a new page or table.
"""

from __future__ import annotations

import re

from .equation_tag import read_tag
from .factorial import FactorialConfig, factorial_replay, select_edit
from .formula_image import choose_image, image_effects
from .line_evidence import line_replay
from .partition import eligible
from .rulings import grid_read
from .view_replay import well_formed_table


def content_edit(base, pred, task):
    """Only local alphanumeric changes. Preserve every delimiter, rule and punctuation."""
    if task == "table":
        if not well_formed_table(pred) or re.findall(r"<[^<>]+>", base) != re.findall(
            r"<[^<>]+>", pred
        ):
            return False
    if re.sub(r"[^\W_]", "", base) != re.sub(r"[^\W_]", "", pred):
        return False
    i = 0
    while i < min(len(base), len(pred)) and base[i] == pred[i]:
        i += 1
    j = 0
    while j < min(len(base), len(pred)) - i and base[-1 - j] == pred[-1 - j]:
        j += 1
    old, new = base[i : len(base) - j], pred[i : len(pred) - j]
    if not new or max(len(old), len(new)) > 2 or not (old + new).isalnum():
        return False
    if len(old) != len(new) and any(a.isdigit() for a in old + new):
        return False
    if re.findall(r"\\[a-zA-Z]+", base) != re.findall(r"\\[a-zA-Z]+", pred):
        return False
    return True


def guarded_read(
    adapter,
    context,
    ctc,
    image,
    task,
    cached,
    limit,
    *,
    line=None,
    registration="columns",
    formula_select="joint",
    **options,
):
    base = cached["pred"]
    stats = dict(triggers=0, route="unchanged", candidates=0)

    def fallback(why):
        return base, cached["n_tokens"], dict(stats, reason=why)

    def accept(pred, route):
        ids = context.encode(pred)
        if len(ids) >= limit or context.tok.decode(ids, skip_special_tokens=True) != pred:
            return fallback("tokenization")
        return pred, len(ids), dict(stats, triggers=1, route=route)

    if not base or cached["at_limit"] or task not in ("text", "formula", "table"):
        return fallback("budget_or_task")
    if task == "text" and line is not None and eligible(image, base):
        pred, n, trace = line_replay(context, ctc, image, cached, limit, **line)
        return pred, n, dict(trace, route="line", candidates=len(trace["edits"]))
    if task == "table":
        pred, reason = grid_read(image, base)
        stats.update(grid=reason)
        if reason == "syntax":
            return fallback("syntax")
        if pred != base:
            return accept(pred, "rulings")
    if task == "formula":
        tag, diagnostics = read_tag(context, image, base)
        stats.update(diagnostics)
        if tag:
            return accept(tag, "tag")

    # Disallow a raw structural edit of a table. An uncertain cell boundary
    # cannot be resolved by a language score after image registration failed.
    cfg = FactorialConfig(**options, units=task == "formula")
    batch = adapter.prepare(image, {"task": task, "sample_id": "guarded"})
    _, _, trace = factorial_replay(adapter, batch, task, cached, limit, cfg)
    edits = trace["edits"]
    stats.update(candidates=len(edits), replay_calls=trace["replay_calls"])
    if task == "formula":
        candidates = image_effects(image, base, edits, registration=registration) if edits else []
        stats.update(verified=len(candidates))
        # Also save the simpler visual-only choice as a fixed, offline comparator.
        visual = choose_image(candidates, mode="image")
        if visual:
            stats.update(image_choice=visual["pred"])
        chosen = choose_image(candidates, clip=cfg.clip, mode=formula_select)
        route = "formula_ink"
    else:
        candidates = [e for e in edits if content_edit(base, e["pred"], task)]
        stats.update(verified=len(candidates))
        chosen = select_edit(candidates, cfg)
        route = "glyph"
    if chosen:
        stats.update(selected=chosen)
        return accept(chosen["pred"], route)
    return fallback("no_evidence")

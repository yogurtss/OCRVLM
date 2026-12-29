"""Post-audit candidate. Evaluate only complete, typed changes to the original read."""

from __future__ import annotations

import re

from .anchored import script_alternatives
from .equation_tag import read_tag
from .formula_image import choose_image, image_effects
from .guarded import guarded_read
from .line_evidence import line_replay
from .rulings import grid_read
from .table_caption import detach_caption
from .view_replay import well_formed_table


def layout_prior(task, s):
    """An intentionally image-free format control. Do not credit it as a visual edit."""
    if task == "text":
        return re.sub(r"(?<=[一-龥]),(?=[一-龥])", "，", s)
    if task != "table":
        return s
    if not well_formed_table(s):
        return s
    lines = s.split("<nl>")
    indices = [
        i
        for i in range(1, len(lines) - 2)
        if re.fullmatch(r"<fcel>[^<]+(?:<ecel>){2,}", lines[i])
        and lines[i + 1].count("<fcel>") * 3 >= 2 * (1 + lines[i].count("<ecel>"))
    ]
    if len(indices) < 2:
        return s
    for i in indices:
        lines[i] = lines[i].replace("<ecel>", "<lcel>")
    alt = "<nl>".join(lines)
    return alt if well_formed_table(alt) else s


def script_choice(image, base, *, budget=6, registration="mass"):
    """Keep the visible atoms fixed. A swap must only change the attachment of an index."""
    proposals = []
    for kind, pred in script_alternatives(base):
        proposals.append(dict(op=kind, pred=pred))
        if len(proposals) >= budget:
            break
    if not proposals:
        return None, dict(candidates=0, verified=0)
    verified = image_effects(image, base, proposals, registration=registration)
    chosen = choose_image(verified, mode="image")
    return chosen, dict(candidates=len(proposals), verified=len(verified))


def selective_read(
    adapter,
    context,
    ctc,
    image,
    task,
    cached,
    limit,
    *,
    line,
    table,
    registration="mass",
    budget=6,
    right=None,
    spans=None,
    require_single_line=False,
    cover_budget=None,
    scope=None,
    verify_band=False,
):
    """Main selective policy after the audit. Format compatibility is always a separate control."""
    base = cached["pred"]
    stats = dict(triggers=0, route="unchanged")

    def fallback():
        return base, cached["n_tokens"], stats

    if not base or cached["at_limit"]:
        return fallback()
    if task == "text":
        if scope is not None:
            from .scoped_fusion import scoped_read

            result = scoped_read(
                context, ctc, image, cached, limit, spans=spans, cover_budget=cover_budget, **scope
            )
            proposed, _, info = result
            if verify_band and info.get("route") == "scope":
                from .edge_replay import shared_band

                if not shared_band(image, base, info["scope"]["band"]):
                    return base, cached["n_tokens"], dict(
                        info,
                        reason="ambiguous_band",
                        route="unchanged",
                        triggers=0,
                        unchecked=proposed,
                    )
            return result
        if spans is not None:
            from .partition import one_text_band
            from .span_fusion import fuse

            pred, n, info = fuse(context, ctc, image, cached, limit, **spans)
            if cover_budget is not None:
                from .cover_fusion import refine

                pred, n, info = refine(context, image, cached, info, spans["margin"], cover_budget)
            changed = pred != base or bool(info.get("native_cover"))
            if require_single_line and changed and not one_text_band(image):
                stats["reason"] = "uncertain_line_count"
                return fallback()
            return pred, n, dict(info, route="spans" if pred != base else "unchanged")
        if line is not None:
            pred, n, info = line_replay(context, ctc, image, cached, limit, **line)
            if pred != base:
                return pred, n, dict(info, route="line")
            stats.update(info)
        if right is not None:
            from .right_context import review

            proposal, details = review(context, image, cached, limit, **right)
            stats.update(details)
            if proposal:
                return (
                    proposal["pred"],
                    proposal["n_tokens"],
                    dict(stats, triggers=1, route="right"),
                )
        return fallback()
    if task == "table" and "reader" not in table:
        return guarded_read(adapter, context, None, image, task, cached, limit, **table)
    if task == "table":

        def read(strip):
            if table["reader"] == "ctc":
                return ctc.read(strip)[0]
            if table["reader"] != "paddle":
                raise ValueError("Unknown caption reader")
            result = next(context.greedy(context.prepare([strip], "text"), limit=96))
            return result["pred"] if not result["truncated"] else ""

        alt, trace = detach_caption(image, base, read)
        stats.update(trace)
        route = "caption"
        if alt == base:
            alt, reason = grid_read(image, base)
            stats.update(grid=reason)
            route = "rulings"
        if alt == base:
            return fallback()
    elif task == "formula":
        alt, trace = read_tag(context, image, base)
        route = "tag"
        stats.update(trace)
        if alt is None:
            choice, details = script_choice(image, base, budget=budget, registration=registration)
            stats.update(details)
            if not choice:
                return fallback()
            alt = choice["pred"]
            stats.update(selected=choice)
            route = "script"
    else:
        return fallback()
    ids = context.encode(alt)
    if len(ids) >= limit or context.tok.decode(ids, skip_special_tokens=True) != alt:
        stats.pop("caption", None)
        stats.pop("outside_row", None)
        return fallback()
    return alt, len(ids), dict(stats, triggers=1, route=route)

"""Verify in-block spelling candidates independently of full-paragraph coverage."""

from __future__ import annotations

import torch

from . import paragraph_edge, paragraph_rows, scope_review
from .word_consensus import revise
from .word_views import compact, word_views


PANELS = ("raw", "padded", "gap", "left", "right")
METHOD = "block_check"


def checked_edits(base, printed):
    raw = base["pred"]
    edits = printed["edits"]
    if revise(raw, edits) != printed["pred"] or (edits and base["at_limit"]):
        raise ValueError("Inconsistent spelling transcript")
    return edits


@torch.inference_mode()
def inspect(ctx, image, base, printed, *, limit, controls):
    """One prompt at a time. The proposed spelling and box never enter the prompt."""
    views = PANELS if controls else ("gap",)
    records = []
    for edit in checked_edits(base, printed):
        a, b, c, d = edit["box"]
        if not (0 <= a < c <= image.width and 0 <= b < d <= image.height):
            raise ValueError("Printed word outside the source image")
        crop = image.crop((a, b, c, d))
        if min(crop.size) < 2:
            records.append(dict(skipped="tiny"))
            continue
        panels = word_views(crop)[0]
        panels["raw"] = crop
        reads = {}
        for name in views:
            batch = ctx.prepare([panels[name]], "text")
            item = next(ctx.greedy(batch, limit=48))
            pred = compact(item["pred"])
            reads[name] = "" if item["truncated"] or "�" in pred else pred
        records.append(dict(reads=reads))
    result = dict(records=records, variants={})
    for name in views:
        edits = [e for e, r in zip(printed["edits"], records, strict=True)
                 if r.get("reads", {}).get(name) == e["new"]]
        final = revise(base["pred"], edits)
        valid = True
        if edits:
            ids = ctx.encode(final)
            valid = bool(ids) and len(ids) < limit and (
                ctx.tok.decode(ids, skip_special_tokens=True) == final
            )
        result["variants"][name] = dict(
            pred=final if valid else base["pred"], accepted=len(edits) if valid else 0,
            rejected_budget=int(not valid),
        )
    return result


def choose(image, base, parent, extent, coverage, printed, rows, checks):
    """Each route returns one complete output. Later checks cannot modify a prior choice."""
    raw = base["pred"]
    edits = checked_edits(base, printed)
    if len(checks["records"]) != len(edits):
        raise ValueError("Missing spelling observations")
    variants = {}
    for name, v in checks["variants"].items():
        valid = [e for e, r in zip(edits, checks["records"], strict=True)
                 if r.get("reads", {}).get(name) == e["new"]]
        if v["rejected_budget"]:
            valid = []
        if v["accepted"] != len(valid) or v["pred"] != revise(raw, valid):
            raise ValueError("Inconsistent spelling check")
        variants["spelling_" + name] = v["pred"]
    retry = paragraph_rows.choose(base, rows)[0][paragraph_rows.METHOD]
    edge = paragraph_edge.choices(image, base, parent)[0]["edge_only"]
    review, _ = scope_review.paragraph(image, base, parent, coverage, printed)
    first = [("rows", retry), ("parts", coverage["pred"]), ("edge", edge)]
    grid = [("grid", extent["pred"])]
    major = grid if extent["reason"] in ("expanded", "retry") else []
    gap = [("gap", variants["spelling_gap"])]

    def pick(seq):
        return next(((k, pred) for k, pred in seq if pred != raw), ("original", raw))

    route, text = pick(first + grid + gap)
    variants.update(
        baseline=raw, review=review, document_extent=extent["pred"],
        printed_agreement=printed["pred"], paragraph_rows=retry, block_check=text,
        block_no_spelling=pick(first + grid)[1],
        block_no_gap=pick(first + grid + [("spelling", printed["pred"])])[1],
        block_major=pick(first + major + gap)[1],
    )
    return variants, route

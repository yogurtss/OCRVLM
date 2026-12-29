"""Combine region-specific checks using only the requested extent and frozen reads."""

from __future__ import annotations

from . import document_guard, paragraph_edge, table_reflow

METHODS = {
    "line": "spanning_fields",
    "word": "confirmed_insert",
    "paragraph": "paragraph_review",
    "table": "document_evidence_preserve",
    "formula": "document_guard",
}


def paragraph(image, primary, alternative, coverage, printed):
    """Prefer a supported larger extent, then a clipped-edge repair, then spelling."""
    base = primary["pred"]
    if coverage["pred"] != base:
        return coverage["pred"], "coverage"
    edge, status = paragraph_edge.choices(image, primary, alternative)
    if edge["edge_only"] != base:
        return edge["edge_only"], status
    if printed["pred"] != base:
        if len(base) != len(printed["pred"]):
            raise ValueError("A spelling-only edit cannot change the length")
        return printed["pred"], "spelling"
    return base, "original"


def preserve_table(primary, candidate):
    """Keep evidence from the caption check separate from resampling proposals."""
    base, new = primary["pred"], candidate["pred"]
    if candidate.get("route") in {"grid", "extent"} and new != base:
        return table_reflow.controls(base, new)["preserve"], table_reflow.differences(base, new)
    return new, None


def formula(primary, candidate):
    """Replay the frozen spacing guard using the recorded proposal and its route."""
    if candidate.get("route") == "grid" and document_guard.reject_switch(
        "formula", primary["pred"], candidate["pred"]
    ):
        return primary["pred"]
    return candidate["pred"]

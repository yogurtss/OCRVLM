"""Separate plausibility of a whole transcript from two risks of switching renderings."""

import unicodedata


def reject_switch(task, original, candidate, *, max_space_jump=0.25):
    """Only applies to grid proposals. Never reclassify a primary structural proposal."""
    if not 0 <= max_space_jump <= 1:
        raise ValueError("Expected a spacing fraction in [0, 1]")
    if task == "text":
        # A page-level likelihood can favor erasing a small numeric field.
        def count(text):
            return sum(c.isdecimal() for c in unicodedata.normalize("NFKC", text))

        if count(candidate) < count(original):
            return "lost_digit"
    if task == "formula":
        # Do not select a substantially different serialization by a global path score.
        def rate(text):
            return sum(c.isspace() for c in text) / max(1, len(text))

        if abs(rate(candidate) - rate(original)) > max_space_jump:
            return "spacing_switch"
    if task not in {"text", "formula", "table"}:
        raise ValueError("Expected a typed block")
    return ""


def guard_grid(task, cached, decision, **options):
    candidate, _, info = decision
    if info.get("route") != "grid":
        return decision
    reason = reject_switch(task, cached["pred"], candidate, **options)
    if not reason:
        return decision
    return (
        cached["pred"],
        cached["n_tokens"],
        dict(info, route="unchanged", triggers=0, reason=reason),
    )

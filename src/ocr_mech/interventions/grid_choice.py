"""Can one extra reading settle a dispute between two views of the same region?"""

from __future__ import annotations

import math
import re

from .document_evidence import valid_proposal
from .document_guard import reject_switch
from .table_reflow import controls


MARGIN = math.log(4)
POLICIES = (
    "independent_grid",
    "third_positive",
    "midpoint",
    "third_equal",
    "third_confirmed",
    "local_b",
    "local_bc",
    "local_letters",
)


def kind(char):
    if "\u4e00" <= char <= "\u9fff":
        return "han"
    if char.isascii() and char.isalpha():
        return "letter"
    if char.isdecimal():
        return "digit"
    return None


def slots(text, context=4):
    """Map each context to a unique index. Never collapse non-identifying repetitions."""
    padded = (None,) * context + tuple(text) + (None,) * context
    blocked = {
        j
        for match in re.finditer(r"<[^>]*>|\\[a-zA-Z]+", text)
        for j in range(match.start(), match.end())
    }
    lookup = {}
    for i in range(len(text)):
        key = padded[i : i + context] + padded[i + context + 1 : i + 2 * context + 1]
        lookup[key] = i if key not in lookup and i not in blocked else -1
    return lookup


def agreed_symbols(a, b, c=None, *, numbers=True):
    """Proposed changes use the original history. Keep closely spaced conflicts out."""
    if a == b or not a or not b or c == "":
        return a
    views = (a, b) if c is None else (a, b, c)
    first, *rest = map(slots, views)
    edits = {}
    for anchor, i in first.items():
        if i < 0:
            continue
        typ = kind(a[i])
        if not typ or not numbers and typ == "digit":
            continue
        indices = [m.get(anchor, -1) for m in rest]
        if min(indices) < 0:
            continue
        alternatives = {s[j] for s, j in zip(views[1:], indices, strict=True)}
        if len(alternatives) != 1:
            continue
        char = alternatives.pop()
        if a[i] != char and kind(char) == typ:
            edits[i] = char
    out = list(a)
    for i, char in edits.items():
        if not any(j in edits for j in range(i - 4, i + 5) if j != i):
            out[i] = char
    return "".join(out)


def guard(task, before, after):
    if after == before:
        return before
    if task == "table":
        return controls(before, after)["preserve"]
    return before if reject_switch(task, before, after) else after


def variants(task, base, second, extent):
    """Parameters are the three logged OCR observations. No references or dataset tags."""
    old, current = base["pred"], second["pred"]
    switched = second.get("route") == "grid"
    previous = guard(task, old, current) if switched else current
    observation = extent.get("observation", {})
    b, c = second.get("alternate"), observation.get("verification")
    if b and observation.get("proposal", b) != b:
        raise ValueError("The verification step changed its proposal")
    fallback = previous if not second.get("grid_attempt") else old
    fixed = dict(
        baseline=old,
        document_evidence=current,
        protected=previous,
        document_extent=extent["pred"],
    )
    out = dict.fromkeys(POLICIES, fallback)
    gaps = second.get("preferences")
    if not gaps:
        if switched:
            raise ValueError("Unscored grid substitution")
        return dict(**fixed, **out)
    if (
        not b
        or not second.get("grid_attempt")
        or len(gaps) != 3
        or not all(math.isfinite(v) for v in gaps)
        or not second.get("native_ids")
        or (switched and current != b)
        or (not switched and current != old)
    ):
        raise ValueError("Expected scored native alternatives on the same image")
    first, proposal, judge = gaps
    allowed = guard(task, old, b)
    tests = {
        "independent_grid": judge > MARGIN,
        "third_positive": judge > 0,
        "midpoint": judge - (first + proposal) / 2 > MARGIN,
        "third_equal": c == b,
        "third_confirmed": c == b and judge > MARGIN,
    }
    for name, use in tests.items():
        if use:
            out[name] = allowed
    for name in ("local_b", "local_bc", "local_letters"):
        if not c and name != "local_b":
            continue
        alt = agreed_symbols(
            old, b, None if name == "local_b" else c, numbers=name != "local_letters"
        )
        if valid_proposal(task, old, alt):
            out[name] = guard(task, old, alt)
    return dict(**fixed, **out)

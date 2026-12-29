"""Generate competing strings from the image and the VLM's own first pass."""

from __future__ import annotations

from ..metrics.behavior import distance


def strength(entry):
    # One letter of saved path cost, in units of a typical glyph's mismatch.
    return entry["gain"] / (0.02 + entry["cost"])


def best(word, mode):
    options = word["options"]
    if not options:
        return None
    if mode == "path":
        return options[0] if strength(options[0]) > 0.7 else None
    if mode == "ink":
        allowed = [o for o in options if o["ink"] >= 0.90 and o["ink_gain"] > 0 and o["robust"]]
    elif mode == "strokes":
        allowed = [
            o
            for o in options
            if o["ink"] >= 0.90
            and o["ink_gain"] > 0
            and o["robust"]
            and o["edge_gain"] > 0
            and strength(o) > 0.35
        ]
    elif mode == "pool":
        allowed = [
            o
            for o in options
            if o["ink"] >= 0.80
            and o["ink_gain"] > 0
            and o["edge_gain"] > 0
            and o["cost"] <= 0.14
            and strength(o) > 0.1
        ]
    else:
        raise ValueError("Unknown candidate rule")
    return max(allowed, key=lambda o: o["ink_gain"], default=None)


def choose(observation, mode):
    edits = []
    for word in observation["words"]:
        winner = best(word, mode)
        if winner is None:
            continue
        edits.append(
            {
                **winner,
                "start": word["start"],
                "old": word["word"],
                "box": word["box"],
                "saved": word["width_error"] - winner["width_error"],
            }
        )
    return edits


def apply(text, edits):
    """Indices always refer to the unedited draft, even when lengths change."""
    cursor, parts = 0, []
    for e in edits:
        a = e["start"]
        b = a + len(e["old"])
        if (
            a < cursor
            or text[a:b] != e["old"]
            or not e["old"]
            or not e["new"]
            or distance(e["old"], e["new"]) != 1
        ):
            raise ValueError("Stale, overlapping or invalid glyph edit")
        parts.extend((text[cursor:a], e["new"]))
        cursor = b
    return "".join([*parts, text[cursor:]])

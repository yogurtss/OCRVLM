"""Check small disagreements between two independent transcriptions against the pixels."""

import re

import numpy as np

from ..metrics import glyph_evidence, registered_edit
from ..metrics.behavior import distance
from . import ink_candidates

RULES = ("swap", "confirm", "protect")


def disagreements(first, second):
    source = list(re.finditer(r"\S+", first))
    other = second.split()
    if not source or len(source) != len(other):
        return []
    out = []
    for m, b in zip(source, other, strict=True):
        a = m[0]
        if a == b:
            continue
        if (
            not glyph_evidence.WORD.fullmatch(a)
            or not glyph_evidence.WORD.fullmatch(b)
            or a.rstrip(".,;:!?").lower() != a.rstrip(".,;:!?")
            or b.rstrip(".,;:!?").lower() != b.rstrip(".,;:!?")
            or a[-1].isalpha() != b[-1].isalpha()
            or (not a[-1].isalpha() and a[-1] != b[-1])
            or distance(a, b) != 1
        ):
            return []
        out.append({"start": m.start(), "old": a, "new": b})
    return out if len(out) * 2 <= len(source) else []


def verify(image, source, second, bank):
    edits = disagreements(source, second)
    if not edits:
        return []
    pixels = np.asarray(image.convert("RGB"))
    layout = bank.align.estimate(pixels, source)
    if not layout:
        return edits
    config, _, pairs = layout
    mapping = {m.start(): b for m, b in pairs}
    font = bank.fonts[config["face"]]
    for e in edits:
        rect = mapping.get(e["start"])
        if rect is None:
            continue
        l, t, r, d, base = rect
        if r - l < 6 or d - t < 3 or r - l > 20 * config["em"]:
            continue
        ink = 1.0 - pixels[t:d, l:r].astype(np.float32).reshape(d - t, -1) / 255
        a, b = [
            registered_edit.views(
                bank.render(font, e[k]), config["em"], base - t, config["size"], ink.shape
            )
            for k in ("old", "new")
        ]
        e["fit"] = glyph_evidence.compare(ink, a, b)
        e["box"] = list(rect[:4])
    return edits


def accept(edit, rule):
    if rule not in RULES:
        raise ValueError("Unknown decision rule")
    fit = edit.get("fit")
    if rule == "swap" or not fit:
        return rule != "confirm"
    if rule == "confirm":
        return fit["ink"] >= 0.8 and fit["ink_gain"] > 0 and fit["edge_gain"] > 0
    # Retain the VLM spelling when both the gray values and strokes favor that spelling.
    return not (
        fit["ink"] - fit["ink_gain"] >= 0.8 and fit["ink_gain"] < 0 and fit["edge_gain"] < 0
    )


def apply(source, edits, rule):
    return ink_candidates.apply(source, [e for e in edits if accept(e, rule)])

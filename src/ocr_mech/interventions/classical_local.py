"""Recover eligible words on pages rejected by the earlier all-or-nothing guard."""

import re

import numpy as np

from ..data.glyph_strips import between_words
from ..metrics import glyph_evidence, registered_edit
from ..metrics.behavior import distance
from . import classical_vote

LOWER = re.compile(r"[a-z]{4,22}([.,;:!?]?)")


def options(source, second):
    first, other = list(re.finditer(r"\S+", source)), second.split()
    if len(first) != len(other):
        return []
    matches = [(m, word) for m, word in zip(first, other, strict=True) if m[0] != word]
    if len(matches) * 2 > len(first):
        return []
    choices = []
    for m, word in matches:
        a, b = LOWER.fullmatch(m[0]), LOWER.fullmatch(word)
        if not a or not b or a[1] != b[1] or distance(m[0], word) > 2:
            continue
        choices.append({"start": m.start(), "old": m[0], "new": word})
    return choices


def inspect(image, source, second, bank):
    choices = options(source, second)
    if not choices:
        return choices
    pixels = np.asarray(image.convert("RGB"))
    layout = bank.align.estimate(pixels, source)
    if not layout:
        return choices
    cfg, _, pairs = layout
    extras = between_words(pixels, source, pairs, cfg["em"])
    mapping = {m.start(): box for m, box in [*pairs, *extras]}
    font = bank.fonts[cfg["face"]]
    for edit in choices:
        rect = mapping.get(edit["start"])
        if rect is None:
            continue
        l, t, r, d, base = rect
        if not 6 <= r - l <= 20 * cfg["em"] or d - t < 3:
            continue
        ink = 1 - pixels[t:d, l:r].astype(np.float32).reshape(d - t, -1) / 255
        a, b = [
            registered_edit.views(
                bank.render(font, edit[key]), cfg["em"], base - t, cfg["size"], ink.shape
            )
            for key in ("old", "new")
        ]
        edit.update(box=list(rect[:4]), fit=glyph_evidence.compare(ink, a, b))
    return choices


def apply(source, edits, confirm=True):
    chosen = [e for e in edits if not confirm or classical_vote.accept(e, "confirm")]
    start = 0
    parts = []
    for e in chosen:
        i = e["start"]
        if i < start or source[i : i + len(e["old"])] != e["old"]:
            raise ValueError("Changed draft")
        parts.extend((source[start:i], e["new"]))
        start = i + len(e["old"])
    return "".join([*parts, source[start:]])

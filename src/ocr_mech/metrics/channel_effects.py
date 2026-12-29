"""Separate sensitivity to two actual spellings from preference for either candidate."""

from collections import defaultdict
from math import isfinite
from statistics import fmean

import numpy as np

from . import ink_channels
from .paired_blocks import holm
from .repeated_spelling import CASES
from .spelling_history import paired


VIEWS = (*ink_channels.VIEWS, "words", "context")
TERMS = ("own", "first", "second", "other", "written", "center", "classified")
HISTORIES = ("X", "O")


def prepare(rgb, positions, size):
    """Reverse two word interiors, their complement, or both. Retain exact channel sums."""
    w, h = size
    mask = np.zeros(rgb.shape[:2], dtype=bool)
    if len(positions) != 2 or min(w, h) <= 0:
        raise ValueError("Two fields required")
    for x, y in positions:
        if min(x, y) < 0 or y+h > mask.shape[0] or x+w > mask.shape[1] or mask[y:y+h, x:x+w].any():
            raise ValueError("Out-of-bounds or overlapping fields")
        mask[y:y+h, x:x+w] = True
    for view in VIEWS:
        if view == "words":
            pixels = np.where(mask[..., None], rgb[:, :, ::-1], rgb)
        elif view == "context":
            pixels = np.where(mask[..., None], rgb, rgb[:, :, ::-1])
        else:
            pixels = ink_channels.transform(rgb, view)
        if not np.array_equal(pixels.sum(2), rgb.sum(2)):
            raise ValueError("Changed channel sum")
        yield view, pixels


def effects(readings):
    """Average over the other printed position and fixed histories before pooling slots."""
    if set(readings) != set(CASES):
        raise ValueError("Four assignments required")
    a = {case: row["first"] for case, row in readings.items()}
    b = {case: row["second"] for case, row in readings.items()}
    if any(set(s) != set(HISTORIES) for s in b.values()) or not all(
        isfinite(v) for case in CASES for v in (a[case], *b[case].values())
    ):
        raise ValueError("Missing or non-finite contrasts")

    def change(position, score):
        def value(x, y):
            return score(x+y if position == 0 else y+x)
        return fmean(value("X", y) - value("O", y) for y in HISTORIES)

    def late(case):
        return fmean(b[case].values())

    def hit(key, val):
        return float(val > 0) if key == "X" else float(val < 0)

    first = change(0, a.get)
    second = change(1, late)
    return dict(
        own=(first + second) / 2, first=first, second=second,
        other=(change(1, a.get) + change(0, late)) / 2,
        written=fmean(v["X"] - v["O"] for v in b.values()),
        center=fmean((a[c] + late(c)) / 2 for c in CASES),
        classified=fmean((hit(c[0], a[c]) + fmean(hit(c[1], v) for v in b[c].values())) / 2
                         for c in CASES),
    )


def pages(records):
    for row in records:
        if set(row) != set(CASES) or any(set(v) != set(VIEWS) for v in row.values()):
            raise ValueError("Incomplete page")
        if len({tuple(v["grid"]) for values in row.values() for v in values.values()}) != 1:
            raise ValueError("Changed visual grid")
        yield {view: effects({k: row[k][view] for k in CASES}) for view in VIEWS}


def summarize(model, records, seed):
    values = defaultdict(list)
    for page in pages(records):
        for term in TERMS:
            for view in VIEWS:
                ref, new = page["rgb"][term], page[view][term]
                values["level", term, view].append(new)
                if view != "rgb":
                    values["difference", term, view].append(ref-new)
            interaction = page["rgb"][term] + page["reverse"][term]
            interaction -= page["words"][term] + page["context"][term]
            values["interaction", term, "words_context"].append(interaction)
    if not values:
        raise ValueError("No aligned pages")
    for (kind, term, view), data in values.items():
        primary = kind == "difference" and term == "own"
        yield dict(model=model, kind=kind, term=term, view=view, primary=primary, **paired(data, seed))


def adjust(rows, models):
    main = [r for r in rows if r["primary"]]
    wanted = {(m, v) for m in models for v in VIEWS if v != "rgb"}
    if len(main) != len(wanted) or {(r["model"], r["view"]) for r in main} != wanted:
        raise ValueError("Incomplete comparison family")
    for r, p in zip(main, holm([r["sign_p"] for r in main]), strict=True):
        r["p_holm"] = p
    return rows

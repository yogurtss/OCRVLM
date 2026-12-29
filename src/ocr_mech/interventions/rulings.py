"""Image-only evidence for OTSL spans. Never move or regenerate cell text."""

from __future__ import annotations

import re

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d

from .view_replay import well_formed_table


def rules(ink, count, orthogonal):
    """Find complete or partial straight runs. Fail closed on uncertain grid registration."""
    length = ink.shape[1]
    window = max(9, round(0.6 * length / orthogonal))
    runs = maximum_filter1d(minimum_filter1d(ink, window, axis=1), window, axis=1)
    support = runs.mean(axis=1)
    possible = np.flatnonzero(support >= min(0.25, 0.7 / orthogonal))
    if len(possible) < count + 1:
        return
    groups = np.split(possible, np.flatnonzero(np.diff(possible) > 2) + 1)
    if len(groups) != count + 1:
        return
    loc = [int(g[support[g].argmax()]) for g in groups]
    if min(np.diff(loc)) < 8 or min(support[loc[0]], support[loc[-1]]) < 0.65:
        return
    return loc


def edge_state(ink, line, low, high):
    """One separator segment, excluding junctions. Thin strokes must be locally continuous."""
    margin = max(2, round(0.12 * (high - low)))
    band = ink[max(0, line - 1) : line + 2, low + margin : high - margin]
    support = band.mean(axis=1).max()
    if support > 0.84:
        return True
    if support < 0.16:
        return False
    return None


def grid_read(image, base):
    """Reconstruct a ruled grid when all local edge states give valid rectangular cells.

    A spanning cell must have a missing interior rule and both neighboring grid
    lines must be independently detected. An unknown, tilted or incomplete
    segment, non-rectangular component or crossed content anchor vetoes the edit.
    """
    if not well_formed_table(base):
        return base, "syntax"
    lines = base.strip().split("<nl>")[:-1]
    tags = [re.findall(r"<([feulx])cel>", r) for r in lines]
    height, width = len(lines), len(tags[0])
    if min(height, width) < 2:
        return base, "small"
    gray = np.asarray(image.convert("L"))
    ink = gray < min(226, np.percentile(gray, 90) - 25)
    ys = rules(ink, height, width)
    if not ys:
        return base, "rows"
    xs = rules(ink.T, width, height)
    if not xs:
        return base, "columns"
    owners = {}
    revised = []
    for i, row in enumerate(tags):
        for j, tag in enumerate(row):
            left = edge_state(ink.T, xs[j], ys[i], ys[i + 1])
            top = edge_state(ink, ys[i], xs[j], xs[j + 1])
            if left is None or top is None:
                return base, "unclear"
            if not ((i or top) and (j or left)):
                return base, "boundary"
            if not left and not top:
                if owners[i - 1, j] != owners[i, j - 1]:
                    return base, "junction"
                new = "x"
                head = owners[i - 1, j]
            elif not top:
                new = "u"
                head = owners[i - 1, j]
            elif not left:
                new = "l"
                head = owners[i, j - 1]
            else:
                new = "f" if tag == "f" else "e"
                head = (i, j)
            if tag == "f" and new != "f":
                return base, "content"
            owners[i, j] = head
            revised.append("<" + new + "cel>")
        if edge_state(ink.T, xs[-1], ys[i], ys[i + 1]) is not True:
            return base, "boundary"
    for j in range(width):
        if edge_state(ink, ys[-1], xs[j], xs[j + 1]) is not True:
            return base, "boundary"
    cells = iter(revised)
    candidate = re.sub("<[feulx]cel>", lambda _: next(cells), base)
    if not well_formed_table(candidate):
        return base, "nonrectangular"
    return candidate, "supported" if base != candidate else "consistent"

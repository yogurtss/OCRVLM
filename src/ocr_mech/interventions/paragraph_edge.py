"""Resolve a disagreement about an edge line while preserving the original body verbatim."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..metrics.behavior import distance
from .line_scope import letters


def cut_edges(image):
    """Find contrast at a physical border and a low-contrast gap before the interior."""
    if min(image.size) < 16:
        return set()
    gray = np.asarray(image.convert("L"), float)
    contrast = gaussian_filter1d(np.abs(np.diff(gray, axis=1)).mean(axis=1), 0.85)
    floor, peak = np.percentile(contrast, [10, 95])
    strength = contrast - floor
    if peak - floor < 2:
        return set()
    sides = set()
    for name, profile in (("top", strength), ("bottom", strength[::-1])):
        edge = profile[0]
        stop = len(profile) // 5
        if (
            edge >= max(1.5, 0.15 * (peak - floor))
            and profile[2:stop].min() <= edge / 3
            and profile[stop:-stop].max() >= 0.5 * (peak - floor)
        ):
            sides.add(name)
    return sides


def digits(text):
    return "".join(c for c in letters(text) if c.isdecimal())


def remainder(text, side):
    if side not in ("top", "bottom"):
        raise ValueError("Unexpected side")
    lines = text.splitlines(keepends=True)
    if len(lines) < 2:
        return None
    # Preserve interior punctuation, indentation and original line separators.
    if side == "top":
        return lines[0], "".join(lines[1:])
    return lines[-1], "".join(lines[:-1]).rstrip("\r\n")


def deletion(longer, shorter):
    """A single unambiguous prefix or suffix accounts for nearly all of the disagreement."""
    if len(longer.splitlines()) != len(shorter.splitlines()) + 1 or "�" in longer + shorter:
        return
    a, b = letters(longer), letters(shorter)
    if not 8 <= len(b) < len(a):
        return
    possibilities = []
    for side in ("top", "bottom"):
        detached, body = remainder(longer, side)
        n = len(letters(detached))
        if n < 4 or digits(body) != digits(shorter):
            continue
        kept = letters(body)
        error = distance(kept, b)
        if 10 * error <= max(len(b), len(kept)) and 3 * (len(a) - len(b)) >= 2 * n:
            possibilities.append((side, body))
    if len(possibilities) == 1:
        return possibilities[0]


def choices(image, baseline, review, extent=None, paragraph=None):
    """All previous candidates must have been generated for this same image and task."""
    if baseline.get("task", "text") != "text":
        raise ValueError("Only use for paragraph OCR")
    raw = baseline["pred"]
    alternate = review.get("alternate") if review.get("grid_attempt") else None
    borders = cut_edges(image)
    reads = dict(edge_only=raw, drop_text=raw, drop_pixels=raw, shorter_grid=raw)
    status = "no_alternative"
    if not baseline["at_limit"] and raw:
        if len(borders) == 1:
            result = remainder(raw, next(iter(borders)))
            if result and len(letters(result[1])) >= 8:
                reads["drop_pixels"] = result[1]
        if alternate and alternate != raw:
            status = "no_match"
            if len(letters(alternate)) < len(letters(raw)):
                reads["shorter_grid"] = alternate
            removed = deletion(raw, alternate)
            added = deletion(alternate, raw)
            if removed:
                side, body = removed
                reads["drop_text"] = body
                status = "unsupported"
                if side in borders:
                    reads["edge_only"] = body
                    status = "drop_" + side
            elif added and added[0] in borders:
                status = "keep_" + added[0]
    if extent is not None:
        confirmed = status.startswith(("drop_", "keep_"))
        reads["edge_extent"] = reads["edge_only"] if confirmed else extent["pred"]
        if paragraph is not None:
            # A large omission verified by independent subregions takes priority over reflow.
            filled = paragraph["pred"] != raw
            reads["paragraph_scope"] = paragraph["pred"] if filled else reads["edge_extent"]
            reads["coverage_only"] = paragraph["pred"] if filled else reads["edge_only"]
    return reads, status

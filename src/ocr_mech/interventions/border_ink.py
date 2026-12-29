"""Veto a line deletion if the discarded ink does not look clipped by the crop."""

from __future__ import annotations

import numpy as np

from .line_scope import Band, letters


def border_ratio(image, band):
    """Compare the outer 2% to the peak row on the heavier discarded side.

    All intensities are measured in the source grid. The edge used here is the
    actual image boundary, not the slope of the projected line.
    """
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    if np.median(gray) < 128:
        gray = 255 - gray
    ink = np.maximum(np.percentile(gray, 85) - gray - 15, 0)
    h, w = gray.shape
    x = (np.arange(w) + 0.5) / w - 0.5
    y = (np.arange(h)[:, None] + 0.5) / h - band.slope * x
    upper = np.sum(ink, axis=1, where=y < band.top)
    lower = np.sum(ink, axis=1, where=y > band.bottom)[::-1]
    top = upper.sum() > lower.sum()
    profile = upper if top else lower
    peak = profile.max()
    rows = max(1, round(h / 50))
    ratio = float(profile[:rows].mean() / peak) if peak else 0.0
    return ratio, "above" if top else "below"


def changed_boundary(base, proposed, at_limit):
    a, b = letters(base), letters(proposed)
    return at_limit or a[:2] != b[:2] or a[-2:] != b[-2:]


def verify(image, baseline, result, *, min_ratio, require_ends=True):
    """A rejected scope edit returns to the original, skipping any extra reader."""
    if not 0 <= min_ratio <= 1:
        raise ValueError("Clipping threshold must be in [0, 1]")
    text, size, info = result
    if info.get("route") not in ("center", "shorter") or text == baseline["pred"]:
        return result
    source = info if info["route"] == "center" else info["isolation"]
    ratio, side = border_ratio(image, Band(**source["band"]))
    changed = changed_boundary(baseline["pred"], text, baseline["at_limit"])
    details = dict(border_ratio=ratio, side=side, changed_boundary=changed)
    if ratio < min_ratio or (require_ends and not changed):
        return (
            baseline["pred"],
            baseline["n_tokens"],
            dict(
                info,
                triggers=0,
                route="veto",
                rejected=info["route"],
                **details,
            ),
        )
    return text, size, dict(info, **details)

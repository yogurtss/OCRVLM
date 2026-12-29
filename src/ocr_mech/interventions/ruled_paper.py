"""Keep the original OCR when the apparent boundary may come from ruled paper."""

from __future__ import annotations

import unicodedata

import numpy as np
from scipy.ndimage import maximum_filter1d


def rule_support(image):
    """Maximum fraction of columns with aligned dark pixels near each edge."""
    w, h = image.size
    gray = np.asarray(image.convert("L").resize((min(w, 768), min(96, h))), dtype=float)
    if np.median(gray) < 128:
        gray = 255 - gray
    ink = np.maximum(0, np.percentile(gray, 85) - gray - 15)
    hits = maximum_filter1d(ink > 45, 3, axis=0)
    h, w = hits.shape
    half = np.linspace(-0.5, 0.5, w)
    x = np.arange(w)
    # Lines that extend outside the image count uncovered columns as misses.
    y = np.arange(-1, round(0.2 * h) + 1)[:, None]
    top = bottom = 0.0
    for slope in np.linspace(-0.16, 0.16, 9):
        rows = y + np.rint(half * h * slope).astype(int)
        valid = (rows >= 0) & (rows < h)
        iy = np.clip(rows, 0, h - 1)
        top = max(top, (valid & hits[iy, x]).mean(1).max())
        bottom = max(bottom, (valid & hits[h - 1 - iy, x]).mean(1).max())
    return float(top), float(bottom)


def veto(image, baseline, result, threshold=0.6):
    """Refuse only changes of scope. Keep unrelated auxiliary decisions intact."""
    if not 0 < threshold <= 1:
        raise ValueError("Rule support must be in (0, 1]")
    pred, n, info = result
    if info["route"] not in {"center", "shorter"} or pred == baseline["pred"]:
        return result
    top, bottom = rule_support(image)
    log = dict(info, top_rule=top, bottom_rule=bottom)
    if min(top, bottom) >= threshold:
        log.update(triggers=0, route="ruled", rejected=info["route"])
        return baseline["pred"], baseline["n_tokens"], log
    return pred, n, log


def compatibility_change(old, new):
    """Auxiliary formatting diagnostic. NFKC equivalence can include non-width changes."""
    return old != new and unicodedata.normalize("NFKC", old) == unicodedata.normalize("NFKC", new)

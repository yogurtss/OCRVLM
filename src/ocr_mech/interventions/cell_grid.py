"""Avoid mistaking aligned cell borders for the edge of a neighboring manuscript line."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d


def fences(image, support=0.8):
    """Return thin, nearly continuous vertical strokes in units of one crop height."""
    w, h = image.size
    if min(w, h) < 16:
        return []
    scale = min(96 / h, 4096 / w, 1)
    if h * scale < 4:
        return []
    gray = np.asarray(image.convert("L").resize((round(w * scale), round(h * scale))), float)
    if np.median(gray) < 128:
        gray = 255 - gray
    h, w = gray.shape
    lo, paper = np.percentile(gray, [2, 85])
    ink = paper - gray > max(22, (paper - lo) * 0.28)
    aligned = maximum_filter1d(ink, 2 * max(1, round(0.02 * h)) + 1, axis=1)
    sustained = aligned.mean(0) >= support
    changes = np.diff(np.r_[0, sustained.astype(int), 0])
    return [
        (int(a) + int(b)) / (2 * h)
        for a, b in zip(np.where(changes == 1)[0], np.where(changes == -1)[0], strict=True)
        if b - a <= 0.18 * h
    ]


def regular(centers):
    """At least four successive cells, tolerating a 15% error on each width."""
    spacing = np.diff(centers)
    for i in range(len(spacing) - 3):
        group = spacing[i:i + 4]
        step = np.median(group)
        if 0.45 <= step <= 1.45 and np.max(abs(group / step - 1)) <= 0.15:
            return True
    return False


def detect(image, *, min_span=0.0):
    """Veto one-pass isolation when several column rules run through the crop."""
    if not 0 <= min_span <= 1:
        raise ValueError("Expected a fraction of the crop width")
    positions = fences(image)
    separated = []
    for x in positions:
        if not separated or x - separated[-1] >= 0.35:
            separated.append(x)
    return (
        len(separated) >= 4 and separated[-1] - separated[0] >= 1.5
        and (positions[-1] - positions[0]) * image.height >= min_span * image.width
    )

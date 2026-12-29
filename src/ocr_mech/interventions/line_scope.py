"""Test whether two readings of a narrow crop cover the same physical line."""

from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from .partition import glyph_width


@dataclass(frozen=True)
class Band:
    """All coordinates are fractions of image height, measured at the mid-column."""

    slope: float
    top: float
    bottom: float
    secondary: int
    retained: float

    def isolate(self, image):
        """Remove neighboring ink without moving or resampling any retained pixel."""
        rgb = np.asarray(image.convert("RGB"))
        h, w = rgb.shape[:2]
        background = np.median(rgb.reshape(-1, 3), axis=0).astype(np.uint8)
        offset = self.slope * ((np.arange(w) + 0.5) / w - 0.5)
        y = (np.arange(h)[:, None] + 0.5) / h - offset
        keep = (y >= self.top) & (y <= self.bottom)
        return Image.fromarray(np.where(keep[:, :, None], rgb, background))


def dominant_band(image, reading):
    """Estimate the central line using slanted ink projections and inter-line valleys.

    An intact second band makes the intended line ambiguous. A clipped strip
    can be quite dark, so testing just its total ink or height is insufficient.
    """
    w, h = image.size
    extent = sum(map(glyph_width, reading))
    if min(h, w) < 8 or extent < 4:
        return None
    pixels = image.convert("L").resize((min(800, w), min(96, h)))
    gray = np.asarray(pixels, dtype=float)
    if np.median(gray) < 128:
        gray = 255 - gray
    ink = np.maximum(np.percentile(gray, 85) - gray - 15, 0)
    rows, cols = ink.shape
    pitch = np.clip(w * rows / h / extent, rows * 0.3, rows)
    y, x = np.nonzero(ink)
    if len(y) < cols * 0.2:
        return None
    weights = ink[y, x]
    x = (x + 0.5) / cols - 0.5
    slopes = np.linspace(-0.9, 0.9, 37)

    def projection(s):
        bins = np.rint(y + rows - x * (s * rows)).astype(int)
        return gaussian_filter1d(np.bincount(bins, weights, minlength=rows * 3), pitch * 0.1)

    projections = np.array([projection(s) for s in slopes])
    mid = rows * 1.5
    central = np.exp(-(((np.arange(3 * rows) - mid) / (rows * 0.35)) ** 2))
    k = int((projections * central).max(axis=1).argmax())
    slope = float(slopes[k])
    density = projections[k]
    peaks, _ = find_peaks(
        density, distance=pitch * 0.6, prominence=density.max() * 0.13, height=density.max() * 0.2
    )
    if not len(peaks):
        return None
    main = max(peaks, key=lambda i: density[i] / (1 + abs(i - mid) / pitch))
    low, high = int(main - pitch * 0.8), int(main + pitch * 0.8)
    intact = 0
    for j in peaks:
        if j == main:
            continue
        if j < main:
            low = max(low, j + density[j:main].argmin())
        else:
            high = min(high, main + density[main:j].argmin())
        centers = j - rows + np.linspace(-0.5, 0.5, 33) * slope * rows
        visible = np.mean((centers >= 0.35 * pitch) & (centers <= rows - 0.35 * pitch))
        intact += int(visible >= 0.75)
    locations = y + rows - x * slope * rows
    fraction = weights[(locations >= low) & (locations <= high)].sum() / weights.sum()
    return Band(slope, float(low / rows - 1), float(high / rows - 1), intact, float(fraction))


def letters(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text) if c.isalnum())


def suspect(base, reading):
    """Disagreement about extent. Never infer the number of lines from newlines alone."""
    a, b = len(letters(base)), len(letters(reading))
    if min(a, b) < 4 or max(a, b) > 192:
        return False
    cutoff = 2 if "\n" in base else max(3, math.ceil(0.12 * min(a, b)))
    return abs(a - b) >= cutoff


def _key(text):
    values, indices = [], []
    for i, c in enumerate(text):
        if not c.isspace():
            values.append(unicodedata.normalize("NFKC", c))
            indices.append(i)
    return values, indices


def match_window(text, query):
    """Fit ALL of query to one contiguous substring. Refuse ambiguous boundaries.

    The dynamic program charges no prefix/suffix deletions on the text side.
    Break equal-cost alignments by fewer gaps, retaining the range of optimal
    starts. Punctuation width is ignored only for alignment, never for output.
    """
    a, idx = _key(text)
    b, _ = _key(query)
    if not a or not b:
        return None
    scale = len(a) + len(b) + 1
    previous = [(0, j, j) for j in range(len(a) + 1)]
    for i, c in enumerate(b, 1):
        current = [(i * (scale + 1), 0, 0)]
        for j, d in enumerate(a, 1):
            edits = [
                (cost + charge, lo, hi)
                for (cost, lo, hi), charge in (
                    (previous[j - 1], int(c != d) * scale),
                    (previous[j], scale + 1),
                    (current[-1], scale + 1),
                )
            ]
            best = min(edits)[0]
            left = min(lo for v, lo, _ in edits if v == best)
            right = max(hi for v, _, hi in edits if v == best)
            current.append((best, left, right))
        previous = current
    best = min(previous)[0]
    spans = [(lo, hi, j) for j, (v, lo, hi) in enumerate(previous) if v == best]
    if len(spans) != 1:
        return None
    start, other, stop = spans[0]
    if start != other or start == stop:
        return None
    return idx[start], idx[stop - 1] + 1, best // scale


def reconcile(base, original, isolated):
    """Preserve the VLM inside a supported window. Return no decision on uncertain fits."""
    if not suspect(base, original) or not isolated or "�" in isolated:
        return None
    n = len(letters(base))
    m = len(letters(isolated))
    if min(n, m) < 4 or max(n, m) > 192 or not suspect(base, isolated):
        return None
    if n > m and n > len(letters(original)):
        hit = match_window(base, isolated)
        if hit is None:
            return None
        start, stop, errors = hit
        if errors * 4 > len(isolated):
            return None
        # Keep punctuation at a known line boundary when there is no competing letter.
        before = base[:start].rsplit("\n", 1)[-1]
        after = base[stop:].split("\n", 1)[0]
        if not letters(before):
            start -= len(before)
        if not letters(after):
            stop += len(after)
        text = base[start:stop].strip()
        if "\n" in text or not suspect(base, text):
            return None
        return text, dict(action="trim", start=start, stop=stop, fit_errors=errors)
    if n < m and original == isolated:
        # The two CTC views have to agree on every added character. Refuse
        # to replace an internal disagreement while extending an endpoint.
        hit = match_window(isolated, base)
        if hit is None:
            return None
        start, stop, errors = hit
        if errors or (start and stop != len(isolated)):
            return None
        text = isolated[:start] + base + isolated[stop:]
        return text, dict(action="extend", start=start, stop=stop, fit_errors=errors)
    return None


def compact(text, reading):
    """Suppress inferred whitespace only between Han glyphs or CJK punctuation."""
    import re

    from ..metrics.behavior import distance

    if not any(c.isspace() for c in text) or any(c.isspace() for c in reading):
        return text
    token = r"[\u3400-\u9fff\u3001-\u3002，！？：；]"
    shortened = re.sub(rf"(?<={token})\s+(?={token})", "", text)
    if any(c.isspace() for c in shortened):
        return text
    if 8 * distance(letters(shortened), letters(reading)) > len(letters(reading)):
        return text
    return shortened

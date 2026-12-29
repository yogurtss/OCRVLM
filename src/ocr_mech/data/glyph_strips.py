"""Sample candidate character spans on a common baseline for classical word recognition."""

from __future__ import annotations

import re
from functools import lru_cache
from itertools import pairwise

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, map_coordinates

from ..interventions.glyph_paths import ALPHABET
from ..metrics.letter_templates import SIZES

PITCH = 30
HEIGHT = 14
Y = (np.arange(-10, 4) + 0.5) / 12
TOKEN = re.compile(r"\S+")


def between_words(pixels, text, pairs, em):
    """Recover an omitted match only if two anchors delimit one word and one ink region."""
    for (a, left), (b, right) in pairwise(pairs):
        _, t, x, d, base = left
        y, top, _, bottom, baseline = right
        if (t, d, base) != (top, bottom, baseline) or y - x < 6 or y - x > 20 * em:
            continue
        gap = list(TOKEN.finditer(text, a.end(), b.start()))
        if len(gap) != 1:
            continue
        idx = np.flatnonzero((pixels[t:d, x:y].mean(2) < 153).any(0))
        if (
            len(idx) < 4
            or idx[0] == 0
            or idx[-1] == y - x - 1
            or np.diff(idx).max() > max(3, round(0.30 * em))
        ):
            continue
        yield gap[0], (x + int(idx[0]), t, x + int(idx[-1]) + 1, d, base)


def sample(pixels, box, em, size):
    """Unfold subpixel antialiasing and resample an entire word to a common scale."""
    left, top, right, bottom, base = box
    if not (
        0 <= left < right <= pixels.shape[1]
        and 0 <= top < bottom <= pixels.shape[0]
        and top <= base <= bottom
        and em > 0
    ):
        raise ValueError("Invalid ink interval")
    scale, shift = SIZES[size]
    width = max(1, round(PITCH * (right - left) / em))
    ink = 1.0 - pixels[top:bottom, left:right].astype(np.float32).reshape(bottom - top, -1) / 255
    y = base - top + (Y - shift) * em * scale - 0.5
    x = (np.arange(width) + 0.5) * ink.shape[1] / width - 0.5
    grid = np.broadcast_arrays(y[:, None], x[None, :])
    patch = map_coordinates(ink, grid, order=1, mode="grid-constant")
    return np.pad(patch, ((0, 0), (1, 1)))


def unit_rows(a):
    return a / np.maximum(1e-6, np.linalg.norm(a, axis=1, keepdims=True))


class StripBank:
    """Each width admits only glyphs with compatible advance, with a stretch penalty."""

    def __init__(self, path):
        font = ImageFont.truetype(str(path), 120)
        self.widths = np.array([font.getlength(c) for c in ALPHABET]) / 120 * PITCH
        if self.widths.min() < 1:
            raise ValueError("Font lacks printable characters")
        layers = []
        for char in ALPHABET:
            tile = Image.new("L", (164, 174))
            ImageDraw.Draw(tile).text((82, 120), char, font=font, fill=255, anchor="ms")
            layers.append(np.asarray(tile, dtype=np.float32) / 255)
        self.ink = gaussian_filter(np.stack(layers), (0.0, 3.5, 3.3))
        self.limit = int(np.ceil(self.widths.max() * 1.3))
        self.templates = lru_cache(maxsize=self.limit)(self._templates)

    def _templates(self, k):
        widths = self.widths
        shift = (k - widths) / (widths + 2.0)
        ids = np.flatnonzero(np.abs(shift) <= 0.32)
        x = ((np.arange(k) + 0.5) / k - 0.5)[None, :] * widths[ids, None] * (120 / PITCH)
        grid = np.broadcast_arrays(
            ids[:, None, None], 119.5 + Y[None, :, None] * 120, 81.5 + x[:, None, :]
        )
        tiles = map_coordinates(self.ink, grid, order=1)
        vectors = unit_rows(tiles.reshape(len(ids), k * HEIGHT))
        return ids, vectors, (0.65 * shift[ids] ** 2).astype(np.float32)

    def costs(self, patch):
        """Combine ink cosine distance and horizontal stretch, weighted by span width."""
        height, length = patch.shape
        if height != HEIGHT or length < 1 or not np.isfinite(patch).all():
            raise ValueError("Mismatched glyph strip")
        stop = min(self.limit, length)
        scores = np.full((len(ALPHABET), length, stop), np.inf, dtype=np.float32)
        for k in range(1, stop + 1):
            ids, vectors, penalty = self.templates(k)
            if not len(ids):
                continue
            window = np.lib.stride_tricks.sliding_window_view(patch, k, axis=1)
            samples = window.transpose(1, 0, 2).reshape(length + 1 - k, -1)
            sim = vectors @ unit_rows(samples).T
            scores[ids, : length + 1 - k, k - 1] = (1.0 - sim + penalty[:, None]) * (
                k / (PITCH * 0.5)
            )
        return scores

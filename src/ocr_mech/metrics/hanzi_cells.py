"""Read a single monospaced Chinese line by projection and nearest glyph templates."""

from __future__ import annotations

from math import ceil

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SIDE = 20


def alphabet():
    # GB 2312 areas 16–87. The reserved positions contribute no templates.
    return "".join(
        bytes((zone + 160, column + 160)).decode("gb2312", errors="ignore")
        for zone in range(16, 88)
        for column in range(1, 95)
    )


def grid(ink):
    """Estimate pitch and phase jointly without reading a text or receiving a count."""
    if ink.ndim != 2:
        raise ValueError("Need one grayscale channel")
    ys, xs = np.where(ink > 42)
    if not len(xs):
        return []
    top, bottom, l, r = int(ys.min()), int(ys.max() + 1), int(xs.min()), int(xs.max() + 1)
    h = bottom - top
    if h < 6 or r - l < 3 * h:
        return []
    projection = ink[top:bottom].mean(0) / 255.0
    possibilities = []
    for pitch in range(max(6, round(h * 0.88)), ceil(h * 1.40) + 1):
        for start in range(max(0, l - pitch // 3), l + 1):
            n = ceil((r - start) / pitch)
            end = start + n * pitch
            if not 4 <= n <= 128 or end > ink.shape[1] or end - r > pitch // 3:
                continue
            cuts = np.arange(start + pitch, end, pitch)
            between = (projection[cuts] + projection[cuts - 1]).mean() / 2
            center = abs((l - start) - (end - r)) / pitch
            score = between + 0.12 * center + 0.15 * abs(pitch / h - 1.07)
            possibilities.append((score, start, pitch, n))
    if not possibilities:
        return []
    _, start, pitch, n = min(possibilities)
    return [[start + j * pitch, top, start + (j + 1) * pitch, bottom] for j in range(n)]


def glyph(ink):
    """Normalize each character's ink rectangle, independently of its original pitch."""
    yy, xx = np.where(ink > 42)
    if not len(xx):
        return np.zeros((SIDE, SIDE), np.float32)
    cut = ink[yy.min() : yy.max() + 1, xx.min() : xx.max() + 1]
    im = Image.fromarray(cut).resize((SIDE, SIDE), Image.Resampling.BILINEAR)
    return np.asarray(im.filter(ImageFilter.GaussianBlur(0.65)), dtype=np.float32) / 255.0


def features(values):
    tiles = np.stack(values)

    def unit(a):
        return a / np.maximum(1.0e-6, np.linalg.norm(a, axis=1, keepdims=True))

    dx = tiles[:, :, 2:] - tiles[:, :, :-2]
    dy = tiles[:, 2:] - tiles[:, :-2]
    strokes = np.concatenate([d.reshape(len(d), -1) for d in (dx, dy)], 1)
    return np.concatenate(
        [unit(tiles.reshape(len(tiles), -1)) * 0.70**0.5, unit(strokes) * 0.30**0.5], 1
    )


def stencil(font, char):
    tile = Image.new("L", (68, 80))
    ImageDraw.Draw(tile).text((34, 40), char, font=font, anchor="mm", fill=255)
    return glyph(np.asarray(tile))


class HanziBank:
    def __init__(self, fonts):
        self.symbols = alphabet()
        self.data = []
        for path in fonts:
            font = ImageFont.truetype(str(path), 48)
            self.data.append(features([stencil(font, c) for c in self.symbols]))
        if not self.data:
            raise ValueError("Need at least one template font")

    def read(self, image):
        ink = 255 - np.asarray(image.convert("L"))
        boxes = grid(ink)
        if not boxes:
            return {"pred": "", "cells": [], "face": None}
        vectors = features([glyph(ink[t:d, l:r]) for l, t, r, d in boxes])
        matrices = [vectors @ data.T for data in self.data]
        face = int(np.argmax([np.median(scores.max(1)) for scores in matrices]))
        cells = []
        for box, scores in zip(boxes, matrices[face], strict=True):
            first = int(scores.argmax())
            score = float(scores[first])
            scores[first] = -np.inf
            cells.append(
                {
                    "box": box,
                    "char": self.symbols[first],
                    "score": score,
                    "gap": score - float(scores.max()),
                }
            )
        return {"pred": "".join(c["char"] for c in cells), "cells": cells, "face": face}

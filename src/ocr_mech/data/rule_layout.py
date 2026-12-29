"""Controlled changes to cell borders, leaving the twelve interior crops untouched."""

from __future__ import annotations

import re

import numpy as np
from PIL import Image, ImageDraw

from ..interventions.cell_grid import fences

SIZE = 64
COUNT = 12
CONDITIONS = ("plain", "horizontal", "vertical", "full", "broken", "broken_full", "repeat")


def choose(image, text):
    """Find the first span of twelve regular cells. Typed text has its own reference."""
    run = re.search(r"[一-鿿]{12}", text)
    if not run:
        return
    x = fences(image)
    for i in range(len(x) - COUNT):
        gap = np.diff(x[i:i + COUNT + 1])
        step = np.median(gap)
        if 0.55 <= step <= 1.15 and np.max(abs(gap / step - 1)) <= 0.22:
            return run.group(), [round(v * image.height) for v in x[i:i + COUNT + 1]]


def handwriting(image, edges):
    """Extract interiors only. Some cells can be incomplete or contain punctuation."""
    cells = []
    for left, right in zip(edges[:-1], edges[1:], strict=True):
        off = max(1, round((right - left) * 0.1))
        y = max(1, round(image.height * 0.1))
        box = (left + off, y, right - off, image.height - y)
        cells.append(image.crop(box).convert("RGB").resize((52, 52), Image.Resampling.LANCZOS))
    return cells


def typed(word, font):
    cells = []
    for c in word:
        tile = Image.new("RGB", (52, 52), "white")
        left, top, right, bottom = font.getbbox(c)
        if min(right - left, bottom - top) <= 0 or max(right - left, bottom - top) > 52:
            raise ValueError("Glyph not in tile")
        ImageDraw.Draw(tile).text(
            ((52 - right - left) // 2, (52 - bottom - top) // 2), c, font=font, fill=(30, 30, 30)
        )
        cells.append(tile)
    return cells


def variants(cells):
    """Two-pixel rules surround but never touch a glyph. Broken rules have equal ink."""
    if len(cells) != COUNT or any(tile.size != (52, 52) for tile in cells):
        raise ValueError("Need exactly twelve 52 by 52 cells")
    plain = Image.new("RGB", (COUNT * SIZE + 8, SIZE + 4), "white")
    for j, cell in enumerate(cells):
        plain.paste(cell, (10 + j * SIZE, 8))
    base = np.asarray(plain)
    vertical = np.zeros(base.shape[:2], bool)
    broken = np.zeros_like(vertical)
    for j in range(COUNT + 1):
        x = 3 + j * SIZE
        vertical[2:-2, x:x + 2] = True
        for k in range(8):
            sx = x + (-3 if k % 2 == 0 else 3)
            y = 2 + k * 8
            broken[y:y + 8, sx:sx + 2] = True
    horizontal = np.zeros_like(vertical)
    horizontal[:2] = horizontal[-2:] = True
    layers = (None, horizontal, vertical, vertical | horizontal, broken, broken | horizontal)
    result = {}
    for name, mask in zip(CONDITIONS[:-1], layers, strict=True):
        page = base.copy()
        if mask is not None:
            if not (page[mask] == 255).all():
                raise ValueError("Rule touches source pixels")
            page[mask] = 65
        result[name] = Image.fromarray(page)
    result["repeat"] = result["vertical"].copy()
    return result

"""Compare the horizontal advance and the vertical occupied intervals of two letters."""

from __future__ import annotations

from math import isfinite
import string

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def profile(font, char):
    """Advance width and vertical ink boundaries, all in hundredths of an em."""
    tile = Image.new("L", (180, 150))
    ImageDraw.Draw(tile).text((24, 100), char, fill=255, anchor="ls", font=font)
    pixels = np.asarray(tile) >= 128
    if not pixels.any() or pixels[[0, -1]].any() or pixels[:, [0, -1]].any():
        raise ValueError("Empty or clipped letter in local typeface")
    changes = np.flatnonzero(np.diff(np.pad(pixels.any(1), 1)))
    return (font.getlength(char), *(int(v)-100 for v in changes))


def alphabet(path):
    font = ImageFont.truetype(str(path), size=100)
    return {c: profile(font, c) for c in string.ascii_lowercase}


def compare(bank, left, right):
    """The ink has to begin and end at similar heights, including any internal gaps."""
    a, b = bank[left], bank[right]
    if (min(len(a), len(b)) < 3 or len(a) % 2 == 0 or len(b) % 2 == 0 or
            not all(map(isfinite, (*a, *b)))):
        raise ValueError("Invalid letter geometry")
    width = abs(a[0]-b[0]) <= 10
    height = max(abs(a[1]-b[1]), abs(a[-1]-b[-1])) <= 10
    runs = len(a) == len(b) and max(abs(x-y) for x, y in zip(a[1:], b[1:], strict=True)) <= 10
    return dict(width=width, height=height, runs=runs, shape=width and runs)

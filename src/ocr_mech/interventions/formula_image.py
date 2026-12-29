"""Direct visual check of mathematical alternatives, without TeX execution."""

from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from ..metrics.mathml import strip_display


def foreground(values):
    """Tight bounding box of visible ink. Faint antialiasing is kept inside the box."""
    peak = float(values.max())
    if peak < 16:
        return
    y, x = np.nonzero(values > peak * 0.24)
    if len(x) < 10:
        return
    return values[y.min() : y.max() + 1, x.min() : x.max() + 1]


@lru_cache(maxsize=1)
def _parser():
    from matplotlib.mathtext import MathTextParser

    return MathTextParser("agg")


@lru_cache(maxsize=128)
def render(tex, font):
    """Parse a bounded subset of math with bundled fonts, failing closed on unknown notation."""
    from matplotlib.font_manager import FontProperties

    body = strip_display(tex)
    if not 1 <= len(body) <= 320 or not body.isascii() or "$" in body or "\n" in body:
        return
    if re.search(r"\\(?:begin|end|tag|text|label|href)|\\\\|\\[\[\]]", body):
        return
    try:
        parsed = _parser().parse(
            "$" + body + "$", dpi=144, prop=FontProperties(math_fontfamily=font, size=22)
        )
        return foreground(np.asarray(parsed.image).astype(np.float32))
    except (ValueError, RuntimeError, OverflowError, RecursionError, TypeError, IndexError):
        return


def embedding(ink, size, registration="columns"):
    if registration == "mass":
        # Quantile registration follows the horizontal distribution of ink and
        # is invariant to the lengths of blank gaps. Do not warp the vertical axis.
        ratio = ink / ink.max()
        weights = ratio.sum(0)
        positions = (np.cumsum(weights) - weights / 2) / weights.sum()
        axis = np.linspace(0, 1, size[0])
        ink = np.asarray([np.interp(axis, positions, row) for row in ratio])
    elif registration != "columns":
        raise ValueError(registration)
    # Spaces between symbols vary by renderer. Keep the vertical coordinates of
    # all visible columns, removing only the columns with no appreciable ink.
    ink = ink[:, ink.max(0) > 0.15 * ink.max()]
    array = np.asarray(
        Image.fromarray(ink.astype(np.float32)).resize(size, Image.Resampling.BILINEAR)
    )
    values = gaussian_filter(array, 1.4).ravel()
    return values / max(float(np.linalg.norm(values)), 1e-6)


def image_effects(image, base, edits, fonts=("cm", "stix"), registration="columns"):
    """Register both reconstructions to the same input box. No label rendering."""
    levels = np.asarray(image.convert("L"), dtype=np.float32)
    ink = foreground(np.maximum(np.percentile(levels, 95) - levels, 0))
    if ink is None:
        return []
    h, w = ink.shape
    size = (min(1024, max(32, round(w * 48 / h))), 48)
    x = embedding(ink, size, registration)
    effects = [[] for _ in edits]
    for font in fonts:
        b = render(base, font)
        if b is None:
            return []
        original = embedding(b, size, registration)
        initial = float(x @ original)
        for e, out in zip(edits, effects, strict=True):
            other = render(e["pred"], font)
            if other is None:
                continue
            alt = embedding(other, size, registration)
            current = float(x @ alt)
            separation = max(1e-5, 1 - float(original @ alt))
            out.append((initial, current, (current - initial) / separation))
    return [dict(e, image=s) for e, s in zip(edits, effects, strict=True) if len(s) == len(fonts)]


def choose_image(edits, min_match=0.55, min_effect=0.25, clip=5.0, mode="joint"):
    selected = None
    best = 0.0
    for e in edits:
        if not e["image"]:
            continue
        agreement = min(row[1] for row in e["image"])
        effect = min(row[2] for row in e["image"])
        if agreement < min_match or effect <= min_effect:
            continue
        if mode == "image":
            gain = effect
        elif mode == "joint":
            gain = e["effects"][0] + clip * min(1.0, effect) - 0.5
        elif mode == "history":
            b, h, d, _ = e["effects"]
            gain = b + min(clip, h - d)
        else:
            raise ValueError(mode)
        if gain > best:
            best, selected = gain, e
    return selected

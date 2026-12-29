"""Look for a detached equation number that the main formula read may have skipped.

The tag is auxiliary information. Keep its recovery separate from changes to the
mathematical expression, both at inference time and during evaluation.
"""

from __future__ import annotations

import re

import numpy as np
from PIL import Image, ImageOps

from ..metrics.mathml import strip_display

BODY = r"(?:[A-Za-z]\.?)?\d{1,4}(?:[.\-]\d{1,4}){0,3}[a-z]?"


def tag_value(pred):
    s = re.sub(r"\s+", "", strip_display(pred)).translate(str.maketrans("（）", "()"))
    s = re.sub(r"\\(?:left|right|quad|,|!)", "", s)
    s = re.sub(r"\\(?:text|mathrm)\{([.a-zA-Z0-9()-]+)\}", r"\1", s)
    match = re.fullmatch(r"\((" + BODY + r")\)|\\tag\{(" + BODY + r")\}", s)
    if match:
        return match[1] or match[2]


def tag_crop(image):
    """Require the last component group to be small, well detached and near the right."""
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    ink = gray < min(205, np.percentile(gray, 90) - 52)
    ys, xs = np.nonzero(ink)
    if len(xs) < 48:
        return
    height = ys.max() - ys.min() + 1
    width = xs.max() - xs.min() + 1
    if width < 3 * height or height < 10:
        return
    cols = np.flatnonzero(ink.any(axis=0))
    gaps = np.diff(cols)
    # A blank strip at least 60% of full ink height, not the gap at the image boundary.
    for idx in reversed(np.flatnonzero(gaps >= 0.60 * height)):
        start = cols[idx + 1]
        w = cols[-1] - start + 1
        if w > 0.28 * width:
            break
        y = np.flatnonzero(ink[:, start:].any(axis=1))
        h = y[-1] - y[0] + 1
        if h < max(8, 0.18 * height) or not 1.05 <= w / h <= 5.8 or gaps[idx] < 1.15 * h:
            continue
        return int(start), int(y[0]), int(cols[-1] + 1), int(y[-1] + 1)


def insert_tag(base, value):
    if not value or not re.fullmatch(BODY, value):
        return
    clean = base.strip()
    core = strip_display(base)
    if core == clean or not core or r"\tag" in core or r"\begin" in core:
        return
    if re.search(r"[（(]" + BODY + r"[）)]\s*[.,]?$", re.sub(r"\s+", "", core)):
        return
    i = base.rfind(core)
    end = i + len(core)
    return base[:end] + r"\tag{" + value + "}" + base[end:]


def read_tag(context, image, base):
    stats = {}
    if r"\tag" in base or r"\begin" in base or strip_display(base) == base.strip():
        return None, stats
    rect = tag_crop(image)
    if not rect:
        return None, stats
    # In one batch, check two registrations against the same OCR prompt.
    crop = image.crop(rect)
    panels = []
    for w, h in ((288, 80), (256, 64)):
        resized = ImageOps.contain(crop, (w, h), Image.Resampling.LANCZOS)
        panel = Image.new("RGB", (336, 112), "white")
        panel.paste(resized, ((336 - resized.width) // 2, (112 - resized.height) // 2))
        panels.append(panel)
    reads = list(context.greedy(context.prepare(panels, "text"), limit=18))
    stats.update(rect=rect, tag_reads=[r["pred"] for r in reads])
    if len(reads) != 2 or any(r["truncated"] for r in reads):
        return None, stats
    a, b = map(tag_value, stats["tag_reads"])
    return (insert_tag(base, a) if a == b else None), stats

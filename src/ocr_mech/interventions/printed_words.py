"""Find printed English words from pixels and CTC frame positions alone."""

from __future__ import annotations

import re

import numpy as np
import torch
from PIL import Image, ImageOps

from .line_evidence import align_frames
from .word_views import compact, slot, word_views

WORDS = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{4,}(?![A-Za-z0-9])")


def panels(image, max_lines=32):
    """Use one-row gaps for small text. Ignore dark or uniformly filled backgrounds."""
    gray = np.asarray(image.convert("L"))
    h, w = gray.shape
    if min(w, h) < 6:
        return []
    ink = gray < min(190, np.percentile(gray, 90) - 50)
    if ink.mean() > 0.4:
        return []
    y = np.flatnonzero(ink.sum(1) >= max(1, round(w / 320)))
    if not len(y):
        return []
    rows = [r for r in np.split(y, np.flatnonzero(np.diff(y) > 1) + 1) if len(r) >= 5]
    if len(rows) > max_lines:
        return []
    out = []
    for row in rows:
        x = np.flatnonzero(ink[row].any(0))
        if not 1.2 <= (x[-1] - x[0] + 1) / len(row) <= 100:
            continue
        left, top = max(0, int(x[0]) - 1), max(0, int(row[0]) - 1)
        right, bottom = min(w, int(x[-1]) + 2), min(h, int(row[-1]) + 2)
        pad = max(1, round(0.15 * (bottom - top)))
        panel = ImageOps.expand(image.crop((left, top, right, bottom)).convert("RGB"), pad, "white")
        out.append(((left, top, right, bottom), pad, panel))
    return out


def word_boxes(panel, text, centers):
    """Snap CTC word edges to nearby whitespace without trimming within a glyph."""
    if len(text) != len(centers) or not text:
        return
    w, h = panel.size
    positions = np.asarray(centers) * w
    if np.any(np.diff(positions) < 0):
        raise ValueError("Nonmonotone CTC emission")
    ink = np.maximum(0.0, 215.0 - np.asarray(panel.convert("L"), dtype=float))
    for m in WORDS.finditer(text):
        i, j = m.span()
        width = np.clip((positions[j - 1] - positions[i]) / (j - i - 1), 1, h)
        if not i:
            left = 0
        else:
            a, b = positions[i - 1 : i + 1]
            at = a if text[i - 1].isspace() else (a + b) / 2
            left = slot(ink, at, 0.58 * width)
        if j == len(text):
            right = w
        else:
            a, b = positions[j - 1 : j + 1]
            at = b if text[j].isspace() else (a + b) / 2
            right = slot(ink, at, 0.58 * width)
        if right - left < 4:
            continue
        nonzero = np.flatnonzero(ink[:, left:right].sum(0))
        if len(nonzero) < 3:
            continue
        start = max(left, int(left + nonzero[0]) - 1)
        stop = min(right, int(left + nonzero[-1]) + 2)
        yield m, (start, 0, stop, h)


def interleave(image, *, reverse=False):
    """Expand the RGB stripe horizontally. No affine fit or external rendering."""
    pixels = np.asarray(image.convert("RGB"))
    if reverse:
        pixels = pixels[:, :, ::-1]
    h, w = pixels.shape[:2]
    gray = Image.fromarray(pixels.reshape(h, w * 3))
    return gray.resize((w * 3, h * 3), Image.Resampling.BICUBIC).convert("RGB")


def views(crop):
    more, _ = word_views(crop)
    return dict(
        raw=crop,
        rgb=interleave(crop),
        bgr=interleave(crop, reverse=True),
        gap=more["gap"],
        spaced=more["spaced"],
    )


@torch.inference_mode()
def locate_words(reader, image):
    """Estimate one-dimensional word positions. Read each line in isolation."""
    for rect, pad, panel in panels(image):
        text, prob = reader.read(panel)
        proc = reader.processor
        size = proc.get_target_size([(panel.height, panel.width)])
        ratio = min(1, size.width / proc.pad_size["width"])
        centers = align_frames(prob, ratio)
        words = []
        for m, box in word_boxes(panel, text, centers):
            crop = panel.crop((box[0], pad, box[2], panel.height - pad))
            x = rect[0] - pad
            bounds = [max(0, x + box[0]), rect[1], min(image.width, x + box[2]), rect[3]]
            words.append(dict(span=list(m.span()), box=bounds, line=m[0], crop=crop))
        yield dict(rect=list(rect), text=text, words=words)


def read_crop(reader, crop, *, audit=True):
    letters = views(crop) if audit else dict(raw=crop, rgb=interleave(crop))
    batches = (("raw",), ("rgb", "bgr"), ("gap", "spaced")) if audit else (("raw",), ("rgb",))
    readings = {}
    for names in batches:
        for k, (s, _) in zip(names, reader.read_bands([letters[n] for n in names]), strict=True):
            readings[k] = compact(s)
    return readings


@torch.inference_mode()
def detected_words(reader, image):
    """Read every line and every proposed word independently of the other lines and pages."""
    for line in locate_words(reader, image):
        for word in line["words"]:
            word.update(read_crop(reader, word.pop("crop")))
        yield line

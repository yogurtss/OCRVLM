"""Read a single line under two different context boundaries in one small batch."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from itertools import pairwise

import numpy as np
import torch
from PIL import Image, ImageFilter, ImageOps

from ..metrics.behavior import edit_grid
from .anchored import aligned_tail


def glyph_width(c):
    return 1 if unicodedata.east_asian_width(c) in "WF" else 0.55


def eligible(image, base):
    if re.search(r"\s", base) or len(base) < 8 or len(base) > 72 or "�" in base:
        return False
    extent = sum(map(glyph_width, base))
    aspect = image.width / image.height
    return 6 <= extent <= 48 and aspect >= 5 and 0.42 <= aspect / extent <= 1.5


def one_text_band(image):
    """Conservative horizontal projection check for a left-to-right reader.

    Count substantial ink bands separated by at least 1/12 of the crop height.
    A single wide two-line block can otherwise look like a short horizontal line.
    This cannot disambiguate skewed or touching lines.
    """
    from scipy.ndimage import uniform_filter

    gray = np.asarray(image.convert("L"), dtype=np.float32)
    h, w = gray.shape
    if np.median(gray) < 128:
        gray = 255 - gray
    local = uniform_filter(gray, size=max(3, h // 3))
    counts = (local - gray > 16).sum(axis=1)
    occupied = np.flatnonzero(counts >= max(2, 0.01 * w, 0.05 * counts.max()))
    if not len(occupied):
        return False
    bands = np.split(occupied, np.flatnonzero(np.diff(occupied) - 1 >= h / 12) + 1)
    return sum(group[-1] - group[0] + 1 >= h / 8 for group in bands) == 1


def split_at_gaps(image, extent, width, offset):
    """Cut near a vertical valley, without access to ground-truth character boxes."""
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    proj = np.maximum(np.percentile(gray, 90) - gray, 0).sum(0)
    step = max(1, round(image.width / extent * 0.035))
    proj = np.convolve(proj, np.ones(step) / step, "same")
    proj = proj / max(float(proj.max()), 1)
    bounds = [0]
    for u in np.arange(width - offset, extent - 1.4, width):
        lo = max(1, round((u - 0.8) * image.width / extent))
        hi = min(image.width, round((u + 0.8) * image.width / extent))
        if hi <= lo:
            continue
        cost = proj[lo:hi] + 0.16 * (np.arange(lo, hi) * extent / image.width - u) ** 2
        bounds.append(lo + int(cost.argmin()))
    return bounds + [image.width]


def panels(image, bounds):
    """Use the same visual-token count for every independent panel, without stretching."""
    crops = []
    for lo, hi in pairwise(bounds):
        crop = image.crop((lo, 0, hi, image.height))
        fitted = ImageOps.contain(crop, (648, 150), Image.Resampling.LANCZOS)
        out = Image.new("RGB", (672, 168), "white")
        out.paste(fitted, ((672 - fitted.width) // 2, (168 - fitted.height) // 2))
        crops.append(out)
    return crops


def substitutions(s, t):
    """Prefer a substitution to an equally short delete/insert alignment."""
    m = edit_grid(s, t)
    i, j = len(s), len(t)
    gap = len(s) + len(t) + 2
    while i or j:
        if i and j and m[i][j] == m[i - 1][j - 1] + (s[i - 1] != t[j - 1]) * (gap - 1):
            if s[i - 1] != t[j - 1]:
                yield i - 1, t[j - 1]
            i -= 1
            j -= 1
        elif i and m[i][j] == m[i - 1][j] + gap:
            i -= 1
        else:
            j -= 1


def agreed_edits(base, readings):
    if len(readings) != 2:
        return []
    votes = Counter(
        pair for val in readings for pair in substitutions(base, re.sub(r"\s+", "", val))
    )
    edits = []
    skip = -1
    for (i, t), n in sorted(votes.items()):
        if n < 2 or i == skip or not t.isalnum() or not base[i].isalnum():
            continue
        end = i + 1
        if end < len(base) and t == base[end] and votes[end, base[i]] == 2:
            # Score both halves of a transposition jointly, never as two duplicates.
            t += base[i]
            skip = end
            end += 1
        edits.append(dict(pos=i, end=end, pred=base[:i] + t + base[end:]))
    return edits


def controls(image, base, i, end):
    """Match the amount of blur, moving its center by half a line as a placebo."""
    w, h = image.size
    weights = [glyph_width(c) for c in base]
    advance = w / sum(weights)
    x = round((sum(weights[:i]) + sum(weights[i:end]) / 2) * advance)
    dx = round(((end - i) * 0.5 + 1) * advance)

    def blur(center):
        left = max(0, min(center - dx, w - 2 * dx))
        view = image.copy()
        box = (left, 0, min(w, left + 2 * dx), h)
        crop = image.crop(box)
        view.paste(
            crop.filter(ImageFilter.GaussianBlur(radius=max(1, 0.23 * min(advance, h)))), box
        )
        return view

    z = x + w // 2 if x < w // 2 else x - w // 2
    return [
        image,
        blur(x),
        blur(z),
        image.filter(ImageFilter.GaussianBlur(radius=max(1, 0.1 * min(advance, h)))),
    ]


def pick(edits, mode, slack, clip):
    """Rank in a single no-edit competition. Modes use the exact same edit pool."""
    selected = None
    best = 0
    for e in edits:
        b, near, far, low = e["effects"]
        support = min(clip, b - near, far - near, b - low)
        if mode == "votes":
            score = 1
        elif mode == "likelihood":
            score = b + slack
        elif mode == "near":
            score = b + min(clip, b - near)
        elif mode == "placebo":
            score = b + min(clip, b - far)
        elif mode == "detail":
            score = b + min(clip, b - low)
        elif mode == "support":
            score = b + support
        elif mode == "combined":
            score = b + max(slack, support)
        else:
            raise ValueError(mode)
        if score > best:
            selected, best = e, score
    return selected


@torch.inference_mode()
def partition_read(
    context,
    image,
    cached,
    limit,
    *,
    slack=1.5,
    clip=5.0,
    horizon=6,
    max_edits=3,
    selector="combined",
):
    """Batch the two partitions. Score full-line continuations only on agreed edits."""
    base = cached["pred"]
    stats = dict(triggers=0, edits=[], panels=0, extra_tokens=0, checks=0)
    if cached["at_limit"] or not eligible(image, base):
        return base, cached["n_tokens"], stats
    extent = sum(map(glyph_width, base))
    splits = [split_at_gaps(image, extent, 4.0, 0.0), split_at_gaps(image, extent, 5.0, 2.5)]
    images = [crop for split in splits for crop in panels(image, split)]
    result = list(context.greedy(context.prepare(images, "text"), limit=24))
    mid = len(splits[0]) - 1
    parts = [result[:mid], result[mid:]]
    readings = [
        "".join(x["pred"] for x in side) for side in parts if not any(x["truncated"] for x in side)
    ]
    stats.update(
        panels=len(result),
        splits=splits,
        readings=readings,
        extra_tokens=sum(len(x["ids"]) for x in result),
    )
    ids = context.encode(base)
    if context.tok.decode(ids, skip_special_tokens=True) != base:
        return base, cached["n_tokens"], stats
    for e in agreed_edits(base, readings)[:max_edits]:
        pred = e["pred"]
        other = context.encode(pred)
        if len(other) >= limit or context.tok.decode(other, skip_special_tokens=True) != pred:
            continue
        eos = context.tok.eos_token_id
        aligned = aligned_tail(ids, other, eos, horizon)
        if not aligned:
            continue
        i, _, _, end, tail = aligned
        variants = controls(image, base, e["pos"], e["end"])
        prompts = context.visual(context.prepare(variants, "text"))
        original, _ = context.forced(prompts, (ids + [eos])[:end], i)
        changed, _ = context.forced(prompts, other[:i] + tail, i)
        stats["edits"].append(dict(e, n_tokens=len(other), effects=(changed - original).tolist()))
        stats["checks"] += 1
    selected = pick(stats["edits"], selector, slack, clip)
    if selected is None:
        return base, cached["n_tokens"], stats
    return selected["pred"], selected["n_tokens"], dict(stats, triggers=1)

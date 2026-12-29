"""Distinguish a caption above the table from an actual spanning header.

The output keeps detached text and the original row separately. Only the table
region should be evaluated against a table-only annotation. Never drop a caption
from the full document transcription.
"""

from __future__ import annotations

import re

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, maximum_filter1d

from ..metrics.behavior import distance
from .view_replay import well_formed_table


def caption_candidate(text):
    """Require one full-width first cell and an independently valid table body."""
    title, sep, rest = text.partition("<nl>")
    if not sep or rest.count("<nl>") < 2 or not well_formed_table(text):
        return
    match = re.fullmatch(r"<fcel>([^<]+)(?:<lcel>)+", title)
    if not match or not well_formed_table(rest):
        return
    content = match[1].strip()
    if 5 <= sum(c.isalnum() for c in content) <= 160:
        return content, rest


def boundary_views(image, rows):
    """Find the first long dark rule at a small unknown slope.

    Compare against both adjacent strips to discount gradual changes of
    illumination. Sample parallel to the rule on the original resolution.
    """
    h, w = image.height, image.width
    pitch = h / rows
    if w < 48 or pitch < 8:
        return
    region = image.crop((0, 0, w, min(h, round(2.5 * pitch))))
    gray = np.asarray(region.convert("L"), dtype=np.float32)
    smooth = gaussian_filter(gray, np.clip(0.035 * pitch, 0.7, 2.0))
    gap = max(3, int(0.17 * pitch))
    # Include a real top border even if the crop starts just above it.
    smooth = np.pad(smooth, ((gap, 0), (0, 0)), mode="edge")
    contrast = np.minimum(smooth[2 * gap :], smooth[: -2 * gap]) - smooth[gap:-gap]
    evidence = np.clip((contrast - 6) / 24, 0, 1)
    ys = np.arange(len(evidence))[:, None]
    xs = np.arange(w)
    score = np.zeros(len(evidence))
    slope = np.zeros(len(evidence))
    limit = min(round(pitch * 0.5), round(w * 0.025))
    for tilt in sorted({0, *range(-limit, limit + 1, max(1, round(limit / 10)))}):
        line = np.rint(ys + (xs / w - 0.5) * tilt).astype(int)
        valid = (line >= 0) & (line < len(evidence))
        weights = evidence[np.clip(line, 0, len(evidence) - 1), xs]
        support = (weights * valid).mean(axis=1)
        stronger = support > score
        score[stronger], slope[stronger] = support[stronger], tilt
    peaks = np.flatnonzero((score == maximum_filter1d(score, 2 * gap + 1)) & (score > 0.5))
    if not len(peaks):
        return
    y = int(peaks[0])
    tilt = int(slope[y])
    top_height = y - round(0.06 * pitch)
    if top_height < max(7, 0.2 * pitch) or y > 1.6 * pitch or y + pitch + abs(tilt) / 2 + 2 > h:
        return

    def view(offset, height):
        strip = image.transform(
            (w, height),
            Image.Transform.AFFINE,
            (1, 0, 0, tilt / w, 1, offset - tilt / 2),
            resample=Image.Resampling.BILINEAR,
            fillcolor="white",
        )
        gray = np.asarray(strip.convert("L"), dtype=np.float32)
        smooth = gaussian_filter(gray, np.clip(0.032 * height, 0.6, 2.0))
        ink = np.maximum(np.percentile(smooth, 70) - smooth, 0).mean(axis=0)
        places = np.flatnonzero(ink > max(5, ink.max() * 0.15))
        if len(places):
            strip = strip.crop((max(0, int(places[0]) - 2), 0, min(w, int(places[-1]) + 3), height))
        return strip.convert("RGB")

    return (
        view(0, top_height),
        view(y + 2, int(pitch)),
        dict(center=y, tilt=tilt, support=float(score[y])),
    )


def similarity(a, b):
    x, y = ["".join(c for c in s.casefold() if c.isalnum()) for s in (a, b)]
    return 1 - distance(x, y) / max(1, len(x), len(y))


def detach_caption(image, base, read):
    """Retain a full-width first row unless its text matches the exterior band."""
    pair = caption_candidate(base)
    if not pair:
        return base, {}
    title, rest = pair
    found = boundary_views(image, base.count("<nl>"))
    if not found:
        return base, {"has_title": True}
    outside, inside, rule = found
    a, b = (similarity(title, read(im)) for im in (outside, inside))
    info = dict(has_title=True, boundary=rule, agreement=[a, b])
    if a < 2 / 3 or a - b < 1 / 3:
        return base, info
    return rest, dict(info, caption=title, outside_row=base[: -len(rest)])


def upper_rule_support(image, boundary):
    """Check for a second parallel rule inside the putative exterior band.

    The initial detector's contrast radius depends on average *row* height.
    A genuine top edge near the crop margin can disappear at that scale.
    Here the radius depends only on the height of the disputed band. Reuse
    the estimated slope and the original detector's contrast scale.
    """
    w = image.width
    height, tilt = boundary["center"], boundary["tilt"]
    radius = max(2, round(height / 10))
    if height < radius * 3 or height >= image.height:
        return 0.0
    band = image.crop((0, 0, w, min(image.height, height + abs(tilt))))
    gray = np.asarray(band.convert("L"), dtype=np.float32)
    gray = gaussian_filter(gray, np.clip(radius / 8, 0.6, 1.5))
    contrast = np.minimum(gray[2 * radius :], gray[: -2 * radius]) - gray[radius:-radius]
    scores = np.clip((contrast - 6) / 24, 0, 1)
    x = np.arange(w)
    y = np.arange(height - 2 * radius)[:, None]
    line = np.rint(y + (x / w - 0.5) * tilt).astype(int)
    valid = (line >= 0) & (line < len(scores))
    return float((valid * scores[np.clip(line, 0, len(scores) - 1), x]).mean(axis=1).max())


def protect_headers(root, rows, base, proposed):
    """Post-hoc ablation. A veto restores the original prediction without a second edit."""
    results = dict(proposed)
    for row in rows:
        key = row["sample_id"]
        item = proposed[key]
        if row["task"] != "table" or item.get("route") != "caption":
            continue
        if item["outside_row"] + item["pred"] != base[key]["pred"]:
            raise ValueError("Header and table do not reconstruct the original prediction")
        with Image.open(root / row["image"]) as image:
            support = upper_rule_support(image, item["boundary"])
        results[key] = dict(base[key] if support > 0.5 else item, upper_rule_support=support)
    return results

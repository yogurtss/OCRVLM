"""Image-only isolation for OCR crops intended to contain one centered line."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from .edge_replay import two_rows
from .line_scope import Band, letters, suspect


def projected_ink(image):
    """Profile every slant on a padded vertical axis. Never inspect a model output."""
    reduced = image.convert("L").resize((min(800, image.width), 96))
    gray = np.array(reduced, dtype=float)
    if np.median(gray) < 128:
        gray = 255 - gray
    ink = np.maximum(np.percentile(gray, 85) - gray - 15, 0)
    h, w = ink.shape
    ys, xs = np.nonzero(ink)
    if len(ys) < w * 0.2:
        return None
    weights = ink[ys, xs]
    ys = ys + 0.5
    xs = (xs + 0.5) / w - 0.5
    slopes = np.linspace(-0.9, 0.9, 37)
    offsets = (ys + h) - slopes[:, None] * (xs * h)
    profiles = np.array([np.bincount(row.astype(int), weights, minlength=3 * h) for row in offsets])
    smooth = gaussian_filter1d(profiles, h / 24, axis=1)
    # Maximize concentration, slightly favoring peaks passing near the center.
    axis = (np.arange(3 * h) + 0.5) / h - 1
    weight = 1 / (1 + ((axis - 0.5) / 0.5) ** 2)
    idx = int(((smooth**2) @ weight).argmax())
    return float(slopes[idx]), profiles[idx], smooth[idx], axis


def center_band(image):
    """Mask a separated fragment only when its center approaches the edge of the crop."""
    aspect = image.width / image.height
    if not 5 <= aspect <= 72 or image.height < 16:
        return None, "domain"
    if two_rows(image):
        return None, "two_rows"
    projection = projected_ink(image)
    if projection is None:
        return None, "empty"
    slope, raw, profile, axis = projection
    h = len(axis) // 3
    peaks, _ = find_peaks(
        profile,
        distance=round(0.28 * h),
        height=profile.max() * 0.12,
        prominence=profile.max() * 0.10,
    )
    interior = [j for j in peaks if 0.2 < axis[j] < 0.8]
    if not interior:
        return None, "no_center"
    main = max(interior, key=lambda i: profile[i] / (1 + 6 * abs(axis[i] - 0.5)))
    low, high = -1.0, 2.0
    for j in peaks:
        if j == main:
            continue
        a, b = sorted((main, j))
        valley = a + int(profile[a:b].argmin())
        if profile[valley] > 0.6 * min(profile[j], profile[main]):
            continue
        centers = axis[j] + slope * np.linspace(-0.5, 0.5, 33)
        if np.mean((centers > 0.18) & (centers < 0.82)) >= 0.75:
            return None, "intact"
        if abs(axis[valley] - axis[main]) < 0.15:
            continue
        if j < main:
            low = max(low, float(axis[valley]))
        else:
            high = min(high, float(axis[valley]))
    retained = float(raw[(axis >= low) & (axis <= high)].sum() / raw.sum())
    if not 0.35 <= retained <= 0.98:
        return None, "mass"
    return Band(slope, low, high, 0, retained), ""


def shortening_or_retry(base, other, at_limit):
    """Guard against sending an intact line through another lossy reconstruction."""
    if "�" in other or "\n" in other or not 4 <= len(letters(other)) <= 192:
        return False
    if at_limit:
        return len(letters(other)) < len(letters(base))
    return suspect(base, other)


@torch.inference_mode()
def center_read(context, image, cached, limit, *, audit=False):
    """Candidate and all geometry decisions use pixels alone. Cache the fixed strip control."""
    old, n = cached["pred"], cached["n_tokens"]
    band, reason = center_band(image)
    info = dict(route="unchanged", reason=reason, triggers=0)
    if not band:
        return old, n, info

    def read(mask):
        result = next(context.greedy(context.prepare([mask.isolate(image)], "text"), limit))
        if result["truncated"] or not result["pred"] or "�" in result["pred"]:
            return old, n
        return result["pred"], len(result["ids"])

    new, size = read(band)
    info.update(band=asdict(band), masked=new)
    if audit:
        info["horizontal"] = read(Band(0.0, 0.2, 0.8, 0, 0.6))[0]
    if new != old and shortening_or_retry(old, new, cached["at_limit"]):
        return new, size, dict(info, route="center", triggers=1)
    return old, n, dict(info, reason="length")

"""Retry a short first line or a capped loop on non-overlapping paragraph rows."""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch

from .document_evidence import _resolution
from .line_scope import letters
from .paragraph_coverage import grams, survey
from .paragraph_prefix import STEPS, depth, usable
from .partition import glyph_width
from .view_replay import resample

METHOD = "paragraph_rows"
CONTROLS = ("width_only", "valid_rows", "zoom_always", "join_rows", "collapse_loop")


def signal(info, original):
    """No text label, dataset field, or model ID is available to this rule."""
    if not info or not 2 <= len(info["peaks"]) <= 12:
        return
    body = letters(original["pred"])
    if original["at_limit"]:
        if len(body) >= 48 and 4 * len(grams(body)) <= len(body) - 3:
            return "loop"
    elif usable(original) and len(body) >= 8:
        if 2 * math.fsum(map(glyph_width, body)) < info["capacity"]:
            return "short"


def strips(image, info):
    gray = np.array(image.convert("L"), dtype=float)
    height, width = gray.shape
    peaks = info["peaks"]
    if not 2 <= len(peaks) <= 12 or not 0 < peaks[0] or peaks[-1] >= height:
        raise ValueError("Unexpected row locations")
    contrast = np.abs(np.diff(gray, axis=1)).mean(axis=1)
    curve = gaussian_filter1d(contrast, max(0.6, min(height / 36, 1.2)))
    cuts = [0]
    for start, end in zip(peaks, peaks[1:]):
        if end <= start:
            raise ValueError("Unordered row peaks")
        cuts.append(start + int(curve[start:end].argmin()))
    cuts.append(height)
    return [image.crop((0, a, width, b)) for a, b in zip(cuts, cuts[1:])]


def collapse(text):
    """A text-only control. Collapse a suffix repeated four or more times."""
    best = text
    for n in range(1, len(text) // 4 + 1):
        suffix = text[-n:]
        copies = 1
        while text.endswith(suffix, 0, len(text) - copies * n) and copies * n < len(text):
            copies += 1
        if copies >= 4 and len(text) - (copies - 1) * n < len(best):
            best = text[:len(text) - (copies - 1) * n]
    return best


def consistent(text, capacity):
    body = letters(text)
    width = math.fsum(map(glyph_width, body))
    return (
        len(body) >= 8 and 0.5 * capacity <= width <= 2 * capacity
        and 2 * len(grams(body)) >= len(body) - 3
    )


def choose(original, log):
    """Produce matched controls from the same actual greedy reads."""
    info = log["survey"]
    reason = signal(info, original)
    if log["reason"] != reason:
        raise ValueError("Inconsistent activation")
    raw = original["pred"]
    variants = dict.fromkeys((METHOD, *CONTROLS), raw)
    stats = dict(short=int(reason == "short"), loop=int(reason == "loop"), retries=0,
                 rows=0, zoom_changed=0, rows_changed=0)
    if not reason:
        if log.get("full") or log.get("strips"):
            raise ValueError("Unexpected retry")
        return variants, stats
    zoom = log.get("full")
    sections = log.get("strips", [])
    n = len(info["peaks"])
    if reason == "loop":
        variants["collapse_loop"] = collapse(raw)
    elif zoom is None:
        raise ValueError("Missing full-view retry")
    zoom_ok = reason == "short" and depth(original, zoom, info["capacity"]) == len(STEPS)
    if zoom and usable(zoom):
        variants["zoom_always"] = zoom["pred"]
    if zoom_ok:
        variants["width_only"] = variants[METHOD] = zoom["pred"]
        stats["zoom_changed"] = 1
    if (not zoom_ok or sections) and len(sections) != n:
        raise ValueError("Incomplete row coverage")
    stats["retries"] = int(reason == "short") + (0 if zoom_ok else n)
    stats["rows"] = 0 if zoom_ok else n
    if sections:
        joined = "\n".join(r["pred"].strip() for r in sections)
        variants["join_rows"] = joined
        body = [letters(r["pred"]) for r in sections]
        if not all(usable(r) for r in sections) or not all(body):
            return variants, stats
        if any(a == b for a, b in zip(body, body[1:])):
            return variants, stats
        if reason == "short":
            ok = depth(original, dict(pred=joined, at_limit=False), info["capacity"]) == len(STEPS)
        else:
            ok = consistent(joined, info["capacity"])
        if ok:
            variants["valid_rows"] = joined
            if not zoom_ok:
                variants[METHOD] = joined
                stats["rows_changed"] = int(joined != raw)
    return variants, stats


@torch.inference_mode()
def observe(adapter, decode, image, original, limit, *, area, scale, controls=False):
    """For single-image use, generate only the views needed by the chosen branch."""
    info = survey(image)
    reason = signal(info, original)
    log = dict(survey=info, reason=reason)
    if not reason:
        return log
    low, high = _resolution(adapter, area)

    def run(view):
        rgb = resample(view, scale, True, low, high)
        batch = adapter.prepare(rgb, dict(sample_id="coverage", task="text"))
        text, n, _ = decode(batch, "text", limit, "baseline")
        return dict(pred=text, n_tokens=n, at_limit=n >= limit)

    if reason == "short" or controls:
        log["full"] = run(image)
        if not controls and depth(original, log["full"], info["capacity"]) == len(STEPS):
            return log
    log["strips"] = [run(block) for block in strips(image, info)]
    return log

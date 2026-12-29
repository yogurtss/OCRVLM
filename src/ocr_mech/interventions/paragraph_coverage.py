"""Check for unread lines in a paragraph using higher resolution and disjoint crops."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
import torch

from ..metrics.behavior import distance
from .document_evidence import _resolution
from .line_scope import letters
from .view_replay import resample


def survey(image):
    """Count rows of horizontal contrast. A capacity is a trigger, never a target length."""
    if min(image.size) < 16:
        return {}
    gray = np.array(image.convert("L"), float)
    h, w = gray.shape
    contrast = np.abs(np.diff(gray, axis=1)).mean(axis=1)
    curve = gaussian_filter1d(contrast, max(0.6, min(h / 36, 1.2)))
    lo, hi = np.percentile(curve, [5, 95])
    peaks, _ = find_peaks(
        curve, distance=max(7, h / 30), prominence=max((hi - lo) * 0.28, 2), height=(hi + lo) / 2
    )
    if len(peaks) < 2:
        return {}
    gaps = [int(j + curve[j:k].argmin()) for j, k in zip(peaks, peaks[1:])]
    middle = [j for j in gaps if 0.12 * h <= j <= 0.88 * h]
    if not middle:
        return {}
    return dict(
        cut=min(middle, key=lambda j: abs(j - h / 2)),
        peaks=peaks.tolist(),
        capacity=float(len(peaks) * w / np.median(np.diff(peaks))),
    )


def should_check(survey, baseline):
    return bool(survey) and (
        baseline["at_limit"] or 2 * len(letters(baseline["pred"])) < survey["capacity"]
    )


def grams(s):
    return {s[j : j + 4] for j in range(len(s) - 3)}


def ordered_evidence(base, high, upper, lower):
    """Find distinct anchors read on their own. A lower anchor must be new to the old read."""
    top, bottom = grams(upper), grams(lower)
    starts = [high.find(p) for p in top - bottom if p in high]
    ends = [high.rfind(p) for p in bottom - top - grams(base) if p in high]
    return bool(starts and ends and min(starts) + 4 <= max(ends))


def controls(baseline, trace):
    """Every reported variant uses a single full reading or the literal split control."""
    old = baseline["pred"]
    results = dict.fromkeys(
        [
            "paragraph_coverage",
            "paragraph_zoom",
            "paragraph_longer",
            "paragraph_join",
            "paragraph_distance",
            "paragraph_anchors",
        ],
        old,
    )
    views = trace.get("views")
    if not views:
        return results, "no_attempt"

    def valid(view):
        return view["pred"].strip() and "�" not in view["pred"] and not view["at_limit"]

    full, upper, lower = (views[k] for k in ("full", "upper", "lower"))
    both = valid(upper) and valid(lower)
    if both:
        results["paragraph_join"] = upper["pred"] + "\n" + lower["pred"]
    if not valid(full):
        return results, "invalid_full"
    text = full["pred"]
    results["paragraph_zoom"] = text
    a, b = letters(old), letters(text)
    if not b or (not baseline["at_limit"] and 2 * len(b) < 3 * len(a)):
        return results, "size"
    results["paragraph_longer"] = text
    if not both:
        return results, "invalid_parts"
    u, v = letters(upper["pred"]), letters(lower["pred"])
    agreement = 3 * distance(u + v, b) <= max(len(u) + len(v), len(b))
    anchors = ordered_evidence(a, b, u, v)
    if agreement:
        results["paragraph_distance"] = text
    if anchors:
        results["paragraph_anchors"] = text
    if not agreement or not anchors:
        return results, "distance" if not agreement else "anchors"
    results["paragraph_coverage"] = text
    return results, "retry" if baseline["at_limit"] else "extended"


@torch.inference_mode()
def review(adapter, decode, image, baseline, limit, *, scale=2.0, area=1003520):
    """Read at most one enlarged paragraph and its two separate parts, in that order."""
    info = survey(image)
    if not should_check(info, baseline):
        return (
            baseline["pred"],
            baseline["n_tokens"],
            dict(
                route="original", triggers=0, reason="adequate" if info else "geometry", survey=info
            ),
        )
    low, high = _resolution(adapter, area)
    row = dict(task="text", sample_id="coverage")
    views = {}
    w, h = image.size
    y = info["cut"]
    for name, region in (
        ("full", image),
        ("upper", image.crop((0, 0, w, y))),
        ("lower", image.crop((0, y, w, h))),
    ):
        batch = adapter.prepare(resample(region, scale, True, low, high), row)
        text, size, _ = decode(batch, "text", limit, "baseline")
        views[name] = dict(pred=text, n_tokens=size, at_limit=size >= limit)
    options, reason = controls(baseline, dict(views=views))
    text = options["paragraph_coverage"]
    changed = text != baseline["pred"]
    size = views["full"]["n_tokens"] if changed else baseline["n_tokens"]
    return (
        text,
        size,
        dict(
            route="zoom" if changed else "original",
            triggers=int(changed),
            reason=reason,
            survey=info,
            views=views,
        ),
    )

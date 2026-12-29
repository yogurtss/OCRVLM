"""Check whether an OCR answer ended after just the first line of a paragraph."""

from __future__ import annotations

import math
import torch

from .document_evidence import _resolution
from .document_extent import expansion
from .line_scope import letters
from .paragraph_coverage import grams, ordered_evidence, should_check, survey
from .partition import glyph_width
from .view_replay import resample


STEPS = ("zoom", "long", "prefix", "capacity", "novel")
SINGLE = "paragraph_prefix"
HYBRID = ("prefix_grid", "prefix_recovery", "prefix_anchors")


def usable(reading):
    text = reading["pred"]
    return bool(not reading["at_limit"] and text.strip() and "�" not in text)


def depth(baseline, candidate, capacity):
    """Consecutive checks passed, from a natural end marker to new four-grams."""
    if not math.isfinite(capacity) or capacity <= 0:
        raise ValueError("Expected positive finite capacity")
    if not candidate or not usable(candidate):
        return 0
    original, text = baseline["pred"], candidate["pred"]
    old, new = letters(original), letters(text)
    if not usable(baseline) or len(old) < 8 or 2 * len(new) < 3 * len(old):
        return 1
    if not expansion(original, text):
        return 2
    # Work in approximate full-width characters, since the pitch is in image rows.
    width = math.fsum(map(glyph_width, new))
    if not 0.5 * capacity <= width <= 2 * capacity:
        return 3
    extra = new[len(old):]
    if len(extra) < 8 or 2 * len(grams(extra) - grams(old)) < len(extra) - 3:
        return 4
    return 5


def choose(baseline, coverage, secondary):
    """D is the 2x whole read. B is the recorded 1.55x proposal, when available."""
    original = baseline["pred"]
    info = coverage.get("survey", {})
    active = should_check(info, baseline)
    views = coverage.get("views")
    if bool(views) != active:
        raise ValueError("Inconsistent coverage trigger")
    output = dict.fromkeys(
        [SINGLE, *HYBRID, "longest_grid", *("d_" + k for k in STEPS[:-1])], original
    )
    if not active:
        if coverage["pred"] != original:
            raise ValueError("Unexpected coverage change")
        return output, dict(attempts=0, second_available=0, d_pass=0, b_pass=0)
    d = views["full"]
    # The first grid protocol only stores complete alternatives in 'alternate'.
    b = None
    if secondary.get("alternate"):
        if not secondary.get("grid_attempt"):
            raise ValueError("Missing sampling attempt")
        b = dict(pred=secondary["alternate"], at_limit=False)
    ok_d, ok_b = (depth(baseline, view, info["capacity"]) for view in (d, b))
    for i, name in enumerate(STEPS[:-1], 1):
        if ok_d >= i:
            output["d_" + name] = d["pred"]
    if ok_d == len(STEPS):
        output[SINGLE] = d["pred"]
    if ok_b == len(STEPS):
        output["prefix_grid"] = b["pred"]
    output["longest_grid"] = max(
        [original] + [v["pred"] for v in (b, d) if v and usable(v)],
        key=lambda s: len(letters(s)),
    )
    selected = coverage["pred"]
    if selected == original:
        selected = output[SINGLE] if ok_d == len(STEPS) else output["prefix_grid"]
        a, z = views["upper"], views["lower"]
        if selected != original and usable(a) and usable(z) and ordered_evidence(
            letters(original), letters(selected), letters(a["pred"]), letters(z["pred"])
        ):
            output["prefix_anchors"] = selected
    else:
        output["prefix_anchors"] = selected
    output["prefix_recovery"] = selected
    return output, dict(
        attempts=1, second_available=int(bool(b)), d_pass=int(ok_d == len(STEPS)),
        b_pass=int(ok_b == len(STEPS)),
    )


@torch.inference_mode()
def single(adapter, decode, image, baseline, limit, *, scale, area):
    """Standalone two-full-view path. No other reader or upper/lower crops."""
    info = survey(image)
    result = dict(attempted=False, accepted=False)
    original = baseline["pred"]
    if not should_check(info, baseline):
        return original, result
    low, high = _resolution(adapter, area)
    row = dict(task="text", sample_id="coverage")
    batch = adapter.prepare(resample(image, scale, True, low, high), row)
    text, size, _ = decode(batch, "text", limit, "baseline")
    n = depth(baseline, dict(pred=text, at_limit=size >= limit), info["capacity"])
    changed = n == len(STEPS)
    return (text if changed else original), dict(
        attempted=True, accepted=changed, checks=n, at_limit=size >= limit
    )

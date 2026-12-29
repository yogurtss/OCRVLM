"""Recheck a line boundary with the original recognizer and no second model."""

from __future__ import annotations

import math
from dataclasses import asdict

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from ..tracing.stop_probe import stop_odds
from .line_scope import dominant_band, letters, match_window, reconcile, suspect
from .partition import glyph_width


def two_rows(image):
    """Independent veto for two intact rows even if a steep projection crosses both.

    Use no transcript or predicted character size. A valley and two strong,
    well-separated interior peaks are evidence for distinct lines.
    """
    gray = np.array(image.convert("L").resize((min(800, image.width), 96)), float)
    if np.median(gray) < 128:
        gray = 255 - gray
    ink = np.maximum(np.percentile(gray, 85) - gray - 15, 0)
    mass = gaussian_filter1d(ink.sum(axis=1), 4.0)
    peaks, _ = find_peaks(mass, height=0.35 * mass.max(), distance=32)
    for i, a in enumerate(peaks):
        for b in peaks[i + 1 :]:
            if a >= 16 and b < 80 and mass[a:b].min() < 0.5 * min(mass[a], mass[b]):
                return True
    return False


def shared_band(image, base, previous):
    """Require compatible unambiguous bands when estimated from either text."""
    if previous["secondary"] or two_rows(image):
        return False
    current = dominant_band(image, base)
    if current is None or current.secondary:
        return False
    # Compare ownership across the entire image, not only at the central column.
    x = np.linspace(-0.5, 0.5, 33)
    a, b = current.top + current.slope * x, current.bottom + current.slope * x
    c, d = previous["top"] + previous["slope"] * x, previous["bottom"] + previous["slope"] * x
    overlap = np.maximum(np.minimum(b, d) - np.maximum(a, c), 0)
    return bool(np.mean(overlap / np.minimum(b - a, d - c)) >= 0.75)


def request(image, base):
    """Only query a second view for implausibly dense or explicitly multiline text."""
    extent = sum(map(glyph_width, base))
    ratio = image.width / image.height
    if not 5 <= ratio <= 72 or not 6 <= len(base) <= 192 or "�" in base:
        return None, "domain"
    if "\n" not in base and ratio / extent >= 0.42:
        return None, "density"
    band = dominant_band(image, base)
    if band is None or band.secondary or two_rows(image):
        return None, "ambiguous"
    if not 0.35 <= band.retained <= 0.99:
        return None, "ink"
    return band, ""


@torch.inference_mode()
def boundary_scores(context, image, ids):
    """Compute the termination odds before each actual emitted token in one teacher pass."""
    if not ids:
        raise ValueError("Need the emitted token trajectory")
    visual = context.visual(context.prepare([image], "text"))
    inputs = context.extend(visual, [ids[:-1]])
    states = context.lm(**inputs, use_cache=False).last_hidden_state[0, -len(ids) :]
    values = []
    for chunk in states.split(32):
        logits = context.head(chunk)
        values.extend(stop_odds(logits, context.eos).tolist())
    if not all(map(math.isfinite, values)):
        raise ValueError("Non-finite trajectory logits")
    return values


def earlier_stop(tok, base, ids, before, after, *, start=0, minimum=0):
    """Find a stop decision suppressed by the removed pixels, with the exact prefix fixed."""
    if len(ids) != len(before) or len(before) != len(after):
        raise ValueError("Misaligned stop scores")
    if tok.decode(ids, skip_special_tokens=True) != base:
        raise ValueError("The generated trajectory does not reconstruct the original read")
    for j, (old, new) in enumerate(zip(before, after, strict=True)):
        if old < 0 < new and j:
            cut = tok.decode(ids[:j], skip_special_tokens=True).rstrip()
            if (
                "�" not in cut
                and base.startswith(cut)
                and len(cut) >= minimum
                and suspect(base[start:], cut[start:])
            ):
                return cut, j
    return base, len(ids)


def onset(base, prefix):
    """Fit only the beginning of a second reading and preserve everything it covers.

    The old continuation can itself contain an earlier copy of the correct
    ending. Look for an onset before deciding which EOS positions are valid.
    """
    prefix = prefix.rstrip("�").strip()[:8]
    if len(letters(prefix)) < 4 or "�" in prefix:
        return None
    match = match_window(base, prefix)
    if match is None:
        return None
    start, stop, errors = match
    if 4 * errors > len(prefix):
        return None
    if not suspect(base, base[start:]):
        start = 0
    else:
        before = base[:start].rsplit("\n", 1)[-1]
        if not letters(before):
            start -= len(before)
    return start, stop


def window(tok, base, ids, before, after, prefix):
    interval = onset(base, prefix)
    if interval is None:
        return base, len(ids), 0
    start, end = interval
    cut, j = earlier_stop(tok, base, ids, before, after, start=start, minimum=end)
    text = cut[start:].strip()
    if not suspect(base, text) or "\n" in text:
        return base, len(ids), 0
    return text, j, start


@torch.inference_mode()
def edge_replay(context, image, cached, limit, *, audit=False, restart_tokens=0):
    """A forward-only intervention. Optional greedy re-reading is a costlier control."""
    base, n = cached["pred"], cached["n_tokens"]
    info = dict(triggers=0, route="unchanged")
    if cached["at_limit"]:
        return base, n, dict(info, reason="at_limit")
    band, reason = request(image, base)
    if band is None:
        return base, n, dict(info, reason=reason)
    ids = cached.get("token_ids")
    if not ids or len(ids) != n:
        raise ValueError("Use baseline predictions with original generated token IDs")
    isolated = band.isolate(image)
    before = boundary_scores(context, image, ids)
    after = boundary_scores(context, isolated, ids)
    text, j = earlier_stop(context.tok, base, ids, before, after)
    info.update(band=asdict(band), stop_before=before, stop_after=after, stop_index=j)
    if not 0 <= restart_tokens < limit:
        raise ValueError("Invalid start budget")
    if not (audit or restart_tokens):
        trial = None
    else:
        trial = next(
            context.greedy(
                context.prepare([isolated], "text"), limit=limit if audit else restart_tokens
            )
        )
    if restart_tokens:
        prefix = context.tok.decode(trial["ids"][:restart_tokens], skip_special_tokens=True)
        info["stop_only"] = text
        text, j, left = window(context.tok, base, ids, before, after, prefix)
        info.update(prefix=prefix, start_char=left, stop_index=j)
    if audit:
        # These controls never influence the decision made above.
        other = trial["pred"]
        if trial["truncated"] or "�" in other or not other:
            other = base
        aligned = reconcile(base, other, other)
        info.update(
            direct_mask=other,
            aligned_mask=aligned[0] if aligned and aligned[1]["action"] == "trim" else base,
        )
    if text == base:
        return base, n, dict(info, reason="no_reversal")
    tokens = context.encode(text)
    if (
        not tokens
        or len(tokens) >= limit
        or context.tok.decode(tokens, skip_special_tokens=True) != text
    ):
        return base, n, dict(info, reason="encoding")
    route = "window" if restart_tokens else "stop"
    return text, len(tokens), dict(info, triggers=1, route=route)

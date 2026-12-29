"""Check the physical extent of a crop before scoring local spelling alternatives."""

from __future__ import annotations

import unicodedata
from dataclasses import asdict

import torch

from .cover_fusion import refine
from .line_scope import compact, dominant_band, letters, reconcile, suspect
from .partition import eligible, glyph_width, one_text_band
from .span_fusion import fuse, lattice


def width_selection(text, record, margin):
    """Test a joint style change after fixing all decisions about written content.

    Only observed fullwidth/halfwidth punctuation pairs may move. The two
    hypotheses have the same letters and normalized punctuation, and are
    scored on the original strings, including EOS.
    """
    selected = record.get("selected", 0)
    if not record.get("scores"):
        return selected
    other = record["line_read"]
    mask = 0
    for i, (a, b, s, t) in enumerate(record["regions"]):
        x, y = text[a:b], other[s:t]
        if record["content"] & (1 << i) or len(x) != len(y):
            continue
        if all(
            u == v
            or (
                unicodedata.category(u).startswith("P")
                and unicodedata.category(v).startswith("P")
                and unicodedata.normalize("NFKC", u) == unicodedata.normalize("NFKC", v)
                and unicodedata.east_asian_width(u) != unicodedata.east_asian_width(v)
            )
            for u, v in zip(x, y, strict=True)
        ):
            mask |= 1 << i
    scores = record["scores"]
    return selected | mask if scores[selected | mask] - scores[selected] > margin else selected


def propose_scope(image, base, reading, reread):
    """One optional masked CTC pass. The callback receives only pixels."""
    if not suspect(base, reading):
        return None, {}
    band = dominant_band(image, reading)
    if band is None:
        return None, {"reason": "no_band"}
    diag = {"band": asdict(band)}
    if band.secondary:
        return None, dict(diag, reason="multiple_bands")
    if len(letters(base)) > len(letters(reading)) and band.retained > 0.99:
        return None, dict(diag, reason="no_margin_ink")
    isolated = reread(band.isolate(image))
    diag["isolated"] = isolated
    decision = reconcile(base, reading, isolated)
    if decision is None:
        return None, dict(diag, reason="uncertain_extent")
    text, info = decision
    return text, dict(diag, **info)


@torch.inference_mode()
def scoped_read(context, ctc, image, cached, limit, *, spans, cover_budget, width=True):
    base = cached["pred"]
    info = dict(triggers=0, route="unchanged")

    def fallback(reason):
        return base, cached["n_tokens"], dict(info, reason=reason)

    def finish(text, route, log):
        if text == base:
            return fallback("agreement")
        path = context.encode(text)
        if (
            not path
            or len(path) >= limit
            or context.tok.decode(path, skip_special_tokens=True) != text
        ):
            return fallback("encoding")
        return text, len(path), dict(log, route=route, triggers=max(1, log.get("triggers", 0)))

    ratio = image.width / image.height
    if cached["at_limit"] or not 6 <= len(base) <= 192 or "�" in base or not 5 <= ratio <= 72:
        return fallback("domain")
    obs = ctc.read(image)
    reading = obs[0]
    info["line_read"] = reading
    if not reading or reading == base or "�" in reading or len(reading) > 144:
        return fallback("agreement" if reading == base else "reading")
    extent = sum(map(glyph_width, reading))
    if 0.3 <= ratio / extent <= 1.5 and len(reading) >= 6:
        text, diag = propose_scope(image, base, reading, lambda im: ctc.read(im)[0])
        if diag:
            info["scope"] = diag
            if diag.get("reason") == "multiple_bands":
                return fallback("multiple_bands")
            if text:
                return finish(compact(text, diag["isolated"]), "scope", info)
    start = compact(base, reading)
    if not eligible(image, start):
        return fallback("domain")
    if not one_text_band(image):
        return fallback("uncertain_line_count")
    initial = cached
    if start != base:
        ids = context.encode(start)
        if (
            not ids
            or len(ids) >= limit
            or context.tok.decode(ids, skip_special_tokens=True) != start
        ):
            return fallback("encoding")
        initial = dict(cached, pred=start, n_tokens=len(ids))
        info["compacted"] = start
    _, _, record = fuse(context, ctc, image, initial, limit, observation=obs, **spans)
    text, _, record = refine(context, image, initial, record, spans["margin"], cover_budget)
    route = "spans" if text != start else "spacing"
    if width and record.get("scores"):
        selected = width_selection(start, record, spans["margin"])
        if selected != record["selected"]:
            text = lattice(start, reading, record["regions"])[selected]
            record["before_width"] = record["selected"]
            record.update(selected=selected, triggers=selected.bit_count())
            record.pop("reason", None)
            route = "width"
    info.update(record)
    if text == base:
        return fallback(record.get("reason", "unchanged"))
    return finish(text, route, info)

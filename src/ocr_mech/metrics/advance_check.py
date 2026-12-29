"""Does changing the advance of one glyph explain an otherwise misaligned word?"""

from __future__ import annotations

from collections import defaultdict
from itertools import groupby
import re

import numpy as np
from scipy.ndimage import gaussian_filter

from . import glyph_neighbors as glyphs, letter_geometry, letter_templates, word_fit


MAIN = "advance"
METHODS = (MAIN, "no_alternative", "dash", "large", "first_choice", "width",
           "shape", "shift", "beats_stretch")


def stretch(mask, start, stop, length):
    """Resample only columns inside a glyph's advance. Keep the other samples unchanged."""
    if (mask.ndim != 2 or not 0 <= start < stop <= mask.shape[1] or length < 1
            or not np.issubdtype(mask.dtype, np.floating)):
        raise ValueError("Invalid glyph interval")
    if length == stop-start:
        return mask.copy()
    x = (np.arange(length)+.5)*(stop-start)/length-.5
    x = np.clip(x, 0, stop-start-1)
    i = x.astype(int)
    weight = (x-i).astype(mask.dtype)
    section = mask[:, start:stop]
    resized = section[:, i]*(1-weight) + section[:, np.minimum(i+1, stop-start-1)]*weight
    return np.concatenate([mask[:, :start], resized, mask[:, stop:]], axis=1)


def warped(font, token, index, other):
    """Approximate a different advance while retaining ink from the original spelling."""
    if (not 0 <= index < len(token) or len(other) != 1 or
            not all(c in letter_templates.ABC for c in (token[index], other))):
        raise ValueError("Expected a lowercase substitution site")
    mask, (dx, dy) = font.getmask2(token, mode="L", anchor="ls")
    pix = np.array(mask, dtype=np.float32).reshape(mask.size[::-1])/255
    orig = round(font.getlength(token[index]))
    alt = round(font.getlength(other))
    left = round(font.getlength(token[:index]))-dx
    # Include a small margin so a glyph at the end may extend to its advance edge.
    pad = max(15, -left, left+orig-pix.shape[1])
    tile = np.pad(pix, ((15, 15), (pad, pad)))
    image = gaussian_filter(stretch(tile, left+pad, left+pad+orig, alt), sigma=(3.5, 3.3))
    ink = np.flatnonzero(image.max(axis=0) > .35)
    if not len(ink):
        raise ValueError("No ink in counterfactual token")
    lo, hi = int(ink[0]), int(ink[-1])
    return image, 15-dy-.5, (lo+hi)/2, hi-lo+1


def rivals(token, wider):
    """Veto alternatives, never used as transcription candidates."""
    if not 2 <= len(token) <= 47:
        raise ValueError("Need room for an insertion or deletion")
    places = range(len(token)+1)
    if wider:
        return {kind: sorted({token[:i]+symbol+token[i:] for i in places})
                for kind, symbol in (("dash", "-"), ("thin", "i"))}
    return {"remove": sorted({token[:i]+token[i+1:] for i in range(len(token))})}


def accepted(note, method):
    if method not in METHODS:
        raise ValueError("Unknown advance rule")
    if method == "width":
        return True
    view = method if method in ("shape", "shift") else "word"
    fit = note[view]
    if fit["best"] < .88 or fit["gain"] <= .05 or fit["width_gain"] <= 0:
        return False
    if method == "first_choice" and note["rank"] != 1:
        return False
    if method == "large" and note["saved"] < .2:
        return False
    if method == "beats_stretch" and fit["best"] <= note["shift"]["best"]:
        return False
    if method in ("no_alternative", "shape", "shift"):
        return True
    denied = note["competing"]
    if set(denied) not in ({"dash", "thin"}, {"remove"}):
        raise ValueError("Missing spacing alternatives")
    return all(fit["best"] > score for k, score in denied.items() if method != "dash" or k != "thin")


def select(notes, method=MAIN):
    """Take at most one unique best proposal in each unchanged word."""
    if method not in METHODS:
        raise ValueError("Unknown advance rule")
    groups = defaultdict(list)
    for note in notes:
        if accepted(note, method):
            groups[tuple(note["box"])].append(note)

    def score(item):
        if method == "width":
            return item["saved"], item["local"]
        view = method if method in ("shape", "shift") else "word"
        return item[view]["best"]

    picked = []
    for group in groups.values():
        peak = max(map(score, group))
        best = [q for q in group if score(q) == peak]
        if len(best) == 1:
            picked.append(best[0])
    return sorted(picked, key=lambda q: q["index"])


def candidates(points, indices, scores, discrepancy, templates):
    advances = templates.advances
    alphabet = letter_templates.ABC
    for j in indices:
        old = points[j].symbol
        prev = float(scores[j, alphabet.index(old)])
        order = np.argsort(scores[j], kind="stable")[::-1]
        for rank, k in enumerate(order[:3], 1):
            new = alphabet[k]
            if new == old:
                continue
            shift = advances(new)-advances(old)
            saved = abs(discrepancy)-abs(discrepancy-shift)
            value = float(scores[j, k])
            if (abs(shift) <= .12 or saved < .10 or value < .90 or value < prev-.06
                    or not letter_geometry.compare(templates.geometry, old, new)["runs"]):
                continue
            yield dict(index=points[j].index, box=list(points[j].rect), old=old, new=new,
                       rank=rank, current=prev, local=value, advance=shift,
                       discrepancy=discrepancy, saved=saved)


def evidence(pixels, points, indices, group, em, size, engine, controls):
    """Refit each candidate in the whole word and compare omission hypotheses on the same grid."""
    q = points[indices[0]]
    left, top, right, bottom = q.rect
    crop = pixels[top:bottom, left:right]
    ink = 1.-crop.astype(np.float32).reshape(bottom-top, -1)/255
    font, token = engine.font, q.token
    offset = q.index - re.search("[a-z]", token).start()

    def fit(render):
        return word_fit.fit(ink, render, em, q.baseline-top, size)

    baseline = fit(word_fit.raster(font, token))
    notes = []
    viable = False
    for candidate in group:
        old, new = candidate["old"], candidate["new"]
        j = candidate["index"]-offset
        if not 0 <= j < len(token) or token[j] != old:
            raise ValueError("Stale letter proposal")
        alt = token[:j]+new+token[j+1:]
        word = word_fit.contrast(baseline, fit(word_fit.raster(font, alt)))
        item = dict(candidate, word=word)
        if controls:
            item["shape"] = word_fit.contrast(baseline, fit(warped(font, alt, j, old)))
            item["shift"] = word_fit.contrast(baseline, fit(warped(font, token, j, new)))
        viable |= accepted(item, "no_alternative")
        notes.append(item)
    objections = {}
    if viable:
        for name, alternatives in rivals(token, group[0]["advance"] > 0).items():
            objections[name] = max(float(fit(word_fit.raster(font, s)).max()) for s in alternatives)
    return [dict(q, competing=objections) for q in notes]


def observe(image, source, before, templates, engine, *, controls=False):
    """Use one local typeface. No new reader, LM probability, box annotations or vocabulary."""
    if len(source) != len(before):
        raise ValueError("Unexpected prior length change")
    pixels = np.asarray(image.convert("RGB"))
    points, em = glyphs.sites(pixels, source, templates.advances)
    if not 10 <= len(points) <= 1024:
        return []
    labels = [letter_templates.ABC.index(e.symbol) for e in points]
    values, scores, size = letter_templates.align(
        letter_templates.sample(pixels, points, em), templates.templates, labels,
    )
    if scores[size] < .90:
        return []
    notes = []
    for rect, members in groupby(range(len(points)), lambda j: points[j].rect):
        indices = list(members)
        site = points[indices[0]]
        token = site.token
        if (len(indices) < 3 or not token.isascii() or not token.isprintable() or
                len(token) > 47 or rect[2]-rect[0] < 3):
            continue
        start = site.index-re.search("[a-z]", token).start()
        if start < 0 or source[start:start+len(token)] != token:
            raise ValueError("Mismatched token start")
        if before[start:start+len(token)] != token:
            continue
        gap = (rect[2]-rect[0])/em+.045-templates.advances(token)
        if abs(gap) < .1:
            continue
        group = list(candidates(points, indices, values[:, size], gap, templates))
        if group:
            found = evidence(pixels, points, indices, group, em, size, engine, controls)
            notes.extend(dict(r, page_fit=float(scores[size]), em=em, size=size) for r in found)
    return notes

"""Test a substitution against the signed change of the rendered word on the same image."""

from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from itertools import groupby

import numpy as np
from PIL import ImageFont
from scipy.ndimage import map_coordinates

from . import advance_check, glyph_neighbors, letter_geometry, letter_templates, print_alignment, word_fit


MAIN = "registered"
ALONE = "standalone"
METHODS = (MAIN, ALONE, "initial", "positive", "no_projection", "no_neighbors", "no_width",
           "no_alternative", "best", "lower", "higher")


def views(stencil, em, baseline, size, shape):
    """Rasterize the same 35 word placements as word_fit.fit, retaining each unit vector."""
    scale, shift = letter_templates.SIZES[size]
    layer, offset, center, span = stencil
    h, w = shape
    if h < 1 or w < 6 or w % 3 or em <= 0:
        raise ValueError("Invalid registration window")
    y = offset+((np.arange(h)+.5-baseline)/em/scale+shift)*120
    x = (np.arange(w)+.5)/3-w/6
    adjustment = np.array(word_fit.WIDTH_OFFSETS)[:, None, None]
    cols = center+(x[None, None, :]+np.asarray(word_fit.SHIFTS)[:, None])*span/(w/3+adjustment)
    coords = np.broadcast_arrays(y[None, :, None], cols.reshape(-1, 1, w))
    samples = map_coordinates(layer, coords, order=1)
    return word_fit.unit(samples.reshape(len(samples), -1))


def contrast(ink, original, candidate):
    """Project the observation relative to the templates' midpoint on their difference."""
    if (original.shape != candidate.shape or original.ndim != 2 or ink.shape != (original.shape[1],)
            or original.shape[0] != len(word_fit.SHIFTS)*len(word_fit.WIDTH_OFFSETS)):
        raise ValueError("Mismatched views")
    a, b = original @ ink, candidate @ ink
    ab = np.einsum("ij,ij->i", original, candidate)
    if not (np.isfinite(a).all() and np.isfinite(b).all() and np.isfinite(ab).all()):
        raise ValueError("Non-finite word comparisons")
    i, j = int(a.argmax()), int(b.argmax())
    # Select a common pose by symmetric normalized agreement with both renderings.
    z = int(np.argmax((a+b)/np.sqrt(np.maximum(1e-6, 2+2*ab))))

    def projection(left, right):
        old, new = original[left], candidate[right]
        direction = new-old
        squared = float(direction @ direction)
        if squared < 1e-8 or min(old @ old, new @ new) < .99:
            return 0.
        return float((2*ink-old-new) @ direction)/(squared+2e-5)

    shifts = len(word_fit.SHIFTS)
    return dict(prior=float(a[i]), best=float(b[j]), gain=float(b[j]-a[i]),
                width_gain=float(b.reshape(-1, shifts)[i//shifts].max()-a[i]),
                position_gain=float(b[i]-a[i]), projection=projection(i, j), common=projection(z, z))


def accept(note, method):
    if method not in METHODS:
        raise ValueError("Unknown registration check")
    minimum = {"lower": .88, "higher": .92}.get(method, .90)
    fit = note["fit"]
    if (min(note["page"], note["context"], fit["best"]) < minimum
            or note["local"] < .85 or fit["gain"] <= 0):
        return False
    if method == "positive":
        return True
    if method != "no_projection" and fit["projection"] <= 1/3:
        return False
    if method != "no_width" and fit["width_gain"] <= 0:
        return False
    if not note["height"] and not (note["support"] > .975 and fit["best"] > .925):
        return False
    gap = note["local"]-note["current"]
    if abs(note["advance"]) > .12:
        if not ((method == "no_projection" or fit["projection"] > .55)
                and fit["gain"] > .05 and note["local"] > .90 and (note["saved"] > .1 or gap > .025)):
            return False
        return method == "no_alternative" or fit["best"] > note["competitor"]
    if method == "no_neighbors":
        return gap > .025
    if note["own"] > max(.95, note["support"]):
        return False
    return (gap > .025 or (gap > -.015 and (method == "no_projection" or fit["common"] > .4)
                          and note["support"] > note["own"]))


def select(observations, source, before, method=MAIN):
    """Prior corrections are locked by word. Near ties are unresolved."""
    if method not in METHODS or len(source) != len(before):
        raise ValueError("Mismatched registration stage")
    groups = defaultdict(list)
    for note in observations:
        start = note["start"]
        word = note["token"]
        idx = note["index"]
        if (not 0 <= start <= idx < start+len(word) <= len(source)
                or source[start:start+len(word)] != word or source[idx] != note["old"]):
            raise ValueError("Stale edit location")
        if before[start:start+len(word)] == word and accept(note, method):
            groups[start].append(note)
    chosen = []
    for start, proposals in sorted(groups.items()):
        best, *rest = sorted(proposals, key=lambda z: -z["fit"]["gain"])
        tolerance = 0. if method == "best" else .01
        if rest and (best["fit"]["gain"]-rest[0]["fit"]["gain"])*len(best["token"]) <= tolerance:
            continue
        chosen.append({k: best[k] for k in ("index", "box", "old", "new")})
    return chosen


def candidates(indices, points, scores, bank, error):
    for j in indices:
        old = points[j].symbol
        current = float(scores[j, letter_templates.ABC.index(old)])
        for k in np.argsort(-scores[j], kind="stable")[:3]:
            new = letter_templates.ABC[k]
            value = float(scores[j, k])
            if new == old or value < .81:
                continue
            step = bank.advances(new)-bank.advances(old)
            saved = abs(error)-abs(error-step)
            nearby = value >= current-.025 and saved > -.13
            wider = abs(step) > .115 and saved > .08 and value > current-.1
            if not (nearby or wider) or (current > .94 and saved <= .08 and value < current-.005):
                continue
            yield j, dict(index=points[j].index, old=old, new=new, current=current,
                          local=value, advance=step, saved=saved,
                          height=letter_geometry.compare(bank.geometry, old, new)["height"])


class Registered:
    def __init__(self, paths):
        if not paths:
            raise ValueError("A local typeface is required")
        self.align = print_alignment.Alignment(paths)
        self.fonts = [ImageFont.truetype(str(p), 120) for p in paths]
        self.render = lru_cache(maxsize=128)(word_fit.raster)

    def read(self, pixels, data, pairs):
        face, em = data["face"], data["em"]
        bank, font = self.align.banks[face], self.fonts[face]
        points = print_alignment.letters_at(pairs, em, bank.advances)
        if not 10 <= len(points) <= print_alignment.MAX_SITES:
            return []
        known = [letter_templates.ABC.index(p.symbol) for p in points]
        values, scores, size = letter_templates.align(
            letter_templates.sample(pixels, points, em), bank.templates, known,
        )
        page = float(scores[size])
        if page < .88:
            return []
        labels = np.array([p.symbol for p in points])
        tags = np.array([p.word for p in points])
        sims = glyph_neighbors.similarities(pixels, points, em)
        local = values[:, size]
        offsets = {box[:4]: token.start() for token, box in pairs}
        records = []
        for rect, group in groupby(range(len(points)), lambda i: points[i].rect):
            indices = list(group)
            if len(indices) < 3 or rect[2]-rect[0] < 3:
                continue
            first = points[indices[0]]
            start, token = offsets[rect], first.token
            error = (rect[2]-rect[0])/em+.045-bank.advances(token)
            proposed = list(candidates(indices, points, local, bank, error))
            if not proposed:
                continue
            left, top, right, bottom = rect
            ink = 1.-pixels[top:bottom, left:right].astype(np.float32).reshape(bottom-top, -1)/255
            target = word_fit.unit(ink.ravel())

            def render(word):
                return views(self.render(font, word), em, first.baseline-top, size, ink.shape)

            original = render(token)
            rivals = {}
            for i, note in proposed:
                j = note["index"]-start
                alternative = token[:j]+note["new"]+token[j+1:]
                fit = contrast(target, original, render(alternative))
                if fit["gain"] <= 0 or fit["best"] < .88:
                    continue
                context = float(np.median([local[k, known[k]] for k in indices if k != i]))
                external = tags != tags[i]

                def support(symbol):
                    return float(np.max(sims[i, external & (labels == symbol)], initial=0.))

                # Compare suspected width changes with omissions before the one-letter decision.
                rival = 0.
                if abs(note["advance"]) > .12 and fit["gain"] > .05:
                    wider = note["advance"] > 0
                    if wider not in rivals:
                        options = advance_check.rivals(token, wider)
                        rivals[wider] = max(float((render(v) @ target).max())
                                             for words in options.values() for v in words)
                    rival = rivals[wider]
                records.append(dict(**note, box=list(rect), start=start, token=token, size=size, fit=fit,
                                    own=support(note["old"]), support=support(note["new"]),
                                    context=context, page=page, competitor=rival))
        return records

    def observe(self, image, source, *, controls=False):
        pixels = np.asarray(image.convert("RGB"))
        plan = self.align.estimate(pixels, source)
        if plan is None:
            return dict(layout=None, registered=[], initial=[])
        layout, initial, registered = plan
        notes = self.read(pixels, layout, registered)
        control = self.read(pixels, layout, initial) if controls else []
        return dict(layout=layout, registered=notes, initial=control)

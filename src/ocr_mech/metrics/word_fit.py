"""Check a proposed letter in a rendering of the entire token, preserving the image coordinates."""

from __future__ import annotations

from collections import defaultdict
import re

import numpy as np
from PIL import ImageFont
from scipy.ndimage import gaussian_filter, map_coordinates

from . import glyph_neighbors as glyphs, letter_templates


MAIN = "word_fit"
CONTROLS = ("require_page", "word_only", "free_width", "fixed_position", "any_gain", "mirror")
WIDTH_OFFSETS = (-1., 0., .5, 1., 1.5)
SHIFTS = tuple(t/4 for t in range(-3, 4))


def raster(font, token):
    """Return an ink array, baseline offset, center and width in the template coordinates."""
    if not (token.isascii() and 1 <= len(token) <= 48 and token.isprintable()):
        raise ValueError("Expected a short printable token")
    mask, (_, dy) = font.getmask2(token, mode="L", anchor="ls")
    pix = np.array(mask, dtype=np.float32).reshape(mask.size[::-1])/255
    image = gaussian_filter(np.pad(pix, 15), sigma=(3.5, 3.3))
    columns = np.flatnonzero(image.max(axis=0) > .35)
    if not columns.size:
        raise ValueError("Empty token template")
    left, right = map(int, (columns[0], columns[-1]))
    return image, 15-dy-.5, (left+right)/2, right-left+1


def unit(a):
    return a/np.maximum(.00001, np.linalg.norm(a, axis=-1, keepdims=True))


def fit(ink, stencil, em, baseline, size):
    """Score all combinations of width correction and lateral displacement for this rendering."""
    if (not 0 <= size < len(letter_templates.SIZES) or em <= 0 or not np.isfinite(em)
            or ink.ndim != 2 or ink.shape[1] % 3 or min(ink.shape) < 1 or ink.shape[1] < 6):
        raise ValueError("Inconsistent ink sample")
    scale, shift = letter_templates.SIZES[size]
    layer, offset, center, span = stencil
    nrows, ncols = ink.shape
    y = np.arange(nrows)+.5-baseline
    x = (np.arange(ncols)+.5)/3-ncols/6
    rows = offset+(y/em/scale+shift)*120
    output = []
    target = unit(ink.ravel())
    for stretch in WIDTH_OFFSETS:
        cols = center+(x[None, :]+np.asarray(SHIFTS)[:, None])*span/(ncols/3+stretch)
        coords = np.broadcast_arrays(rows[None, :, None], cols[:, None, :])
        views = map_coordinates(layer, coords, order=1)
        output.append(unit(views.reshape(len(SHIFTS), -1)) @ target)
    scores = np.asarray(output)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite word score")
    return scores


def contrast(original, candidate):
    if (original.shape != (len(WIDTH_OFFSETS), len(SHIFTS)) or original.shape != candidate.shape
            or not np.isfinite(original).all() or not np.isfinite(candidate).all()):
        raise ValueError("Inconsistent alignment scores")
    i, j = np.unravel_index(original.argmax(), original.shape)
    prev = float(original[i, j])
    after = float(candidate.max())
    return dict(prior=prev, best=after, gain=after-prev,
                width_gain=float(candidate[i].max())-prev, position_gain=float(candidate[i, j])-prev)


def keep(note, method):
    if method not in (MAIN, *CONTROLS):
        raise ValueError("Unknown word check")
    q = note["mirror" if method == "mirror" else "word"]
    if q["gain"] <= 0:
        return False
    if method == "any_gain":
        return True
    if note["peer"] and method != "word_only":
        return True
    if method == "require_page" or q["best"] < .90:
        return False
    if method == "fixed_position":
        return q["position_gain"] > 0
    return method == "free_width" or q["width_gain"] > 0


def select(notes, method):
    """Limit the additional step to one edit per token. Do not break exact ties."""
    if method not in (MAIN, *CONTROLS):
        raise ValueError("Unknown word check")
    kind = "mirror" if method == "mirror" else "word"
    candidates = defaultdict(list)
    for r in notes:
        if keep(r, method):
            candidates[tuple(r["box"])].append(r)
    result = []
    for group in candidates.values():
        peak = max(r[kind]["gain"] for r in group)
        best = [r for r in group if r[kind]["gain"] == peak]
        if len(best) == 1:
            result.append(best[0])
    return sorted(result, key=lambda e: e["index"])


class WordFit:
    def __init__(self, path):
        self.font = ImageFont.truetype(str(path), 120)
        self.advance = glyphs.Advances(path)

    def observe(self, image, source, shaped, candidates, *, controls=False):
        """The earlier geometry edits stay locked. Never obtain words from other images."""
        if len(source) != len(shaped):
            raise ValueError("An earlier substitution changed the length")
        edits = candidates["type_only"]["edits"]
        if not edits:
            return []
        paired = {(r["index"], r["new"]) for r in candidates["templates"]["edits"]}
        pixels = np.asarray(image.convert("RGB"))
        points, em = glyphs.sites(pixels, source, self.advance)
        placed = {p.index: p for p in points}
        anchors = {i: t for t in re.finditer(r"\S+", source) for i in range(t.start(), t.end())}
        cache, observations = {}, []
        for edit in edits:
            j = edit["index"]
            if j not in placed or j not in anchors:
                raise ValueError("Unaligned letter proposal")
            site, token = placed[j], anchors[j]
            if (list(site.rect) != edit["box"] or token[0] != site.token or
                    not shaped[j] == source[j] == edit["old"] or edit["old"] == edit["new"]):
                raise ValueError("Inconsistent letter proposal")
            word = shaped[token.start():token.end()]
            i = j-token.start()
            alt = word[:i]+edit["new"]+word[i+1:]
            left, top, right, bottom = site.rect
            if (len(word) > 48 or not word.isascii() or not word.isprintable() or right-left < 2):
                continue
            size = edit["size"]
            crop = pixels[top:bottom, left:right]
            res = dict(edit, peer=(j, edit["new"]) in paired)
            for name in (("word", "mirror") if controls else ("word",)):
                patch = crop if name == "word" else crop[:, ::-1, :]
                ink = 1.-patch.astype(np.float32).reshape(bottom-top, -1)/255
                key = site.rect, name, size
                if key not in cache:
                    cache[key] = fit(ink, raster(self.font, word), em, site.baseline-top, size)
                proposal = fit(ink, raster(self.font, alt), em, site.baseline-top, size)
                res[name] = contrast(cache[key], proposal)
            observations.append(res)
        return observations

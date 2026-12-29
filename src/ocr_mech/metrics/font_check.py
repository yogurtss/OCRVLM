"""Check an existing proposed substitution against a library of possible word shapes."""

from functools import lru_cache
import re

import numpy as np
from PIL import ImageFont

from . import print_support, word_fit


MAIN = "font_check"
METHODS = (MAIN, "free_face", "margin_only", "different", "sensitive", "tolerant", "first_two",
           "last_two", "vote", "strict", "weak", "high", "all_sizes", "center", "invert")


def extent(ink, axis):
    locations = np.flatnonzero(ink.max(axis=axis) > .35)
    if not locations.size:
        return None
    return (int(locations[0])+int(locations[-1]))/2, int(locations[-1]-locations[0]+1)


def coordinates(stencil, sample, axis, size, channels):
    """Locate a word in its own ink bounds, with the same 25 poses per axis for each hypothesis."""
    center, span = stencil[axis]
    origin, pixels = sample[axis]
    shifts = np.arange(-2, 3)[:, None, None]*channels/3
    offsets = np.arange(-2, 3)[None, :, None]*channels/2
    x = np.arange(size)-origin
    return (center+span*(x+shifts)/(pixels+offsets)).reshape(-1, size).astype(np.float32)


def interpolate(source, x):
    x = np.clip(x, 0, source.shape[-1]-1)
    i = np.minimum(x.astype(np.int32), source.shape[-1]-2)
    weight = x-i.astype(np.float32)
    return source[..., i]*(1-weight)+source[..., i+1]*weight


def score(stencil, ink, bounds):
    domain = [extent(stencil, 0), extent(stencil, 1)]
    if None in domain:
        raise ValueError("Empty rendering")
    h, w = ink.shape
    x = coordinates(domain, bounds, 0, w, 3)
    y = coordinates(domain, bounds, 1, h, 1)
    cols = interpolate(stencil, x).transpose(1, 2, 0)
    norm = np.linalg.norm(ink)
    best = 0.
    centered = 0.
    # Bound temporary storage even when a long token uses a large font.
    for j in range(0, len(y), 5):
        tiles = interpolate(cols, y[j:j+5])
        dot = np.einsum("abcd,db->ac", tiles, ink)
        scale = np.sqrt(np.einsum("abcd,abcd->ac", tiles, tiles))
        similarity = dot/np.maximum(scale*norm, 1e-7)
        best = max(best, float(similarity.max()))
        if j == 10:
            centered = float(similarity[12, 2])
    return best, centered


class Library:
    def __init__(self, paths):
        if len(paths) != 4 or len(set(paths)) != 4:
            raise ValueError("Supply four different local reference fonts")
        self.fonts = [ImageFont.truetype(str(path), 120) for path in paths]
        self.render = lru_cache(maxsize=96)(word_fit.raster)

    def measure(self, image, original, proposed, accepted):
        edits = print_support.edits(original, proposed)
        keys = {item["index"]: item for item in accepted}
        if len(keys) != len(accepted) or any(item["index"] not in keys for item in edits) or len(keys) != len(edits):
            raise ValueError("Need one registration for each accepted change")
        if not edits:
            return []
        tokens = {i: token.span() for token in re.finditer(r"\S+", original) for i in range(*token.span())}
        rgb = np.asarray(image.convert("RGB"))
        h, w = rgb.shape[:2]
        for edit in edits:
            i = edit["index"]
            item = keys[i]
            if any(item[k] != v for k, v in edit.items()):
                raise ValueError("Inconsistent evidence")
            if "box" not in item:
                continue
            lft, top, right, bottom = item["box"]
            if not 0 <= lft < right <= w or not 0 <= top < bottom <= h:
                raise ValueError("Out-of-crop word")
            a, b = tokens[i]
            before = proposed[a:i]+original[i]+proposed[i+1:b]
            after = proposed[a:b]
            if (not 1 <= len(before) <= 48 or not before.isascii() or not before.isprintable()
                    or (right-lft)*(bottom-top) > 24000):
                continue
            ink = 1.-rgb[top:bottom, lft:right].astype(np.float32).reshape(bottom-top, -1)/255
            bounds = [extent(ink, 0), extent(ink, 1)]
            if any(not v or v[1] < n for v, n in zip(bounds, (6, 2), strict=True)):
                continue
            fits = np.array([[score(self.render(font, token)[0], ink, bounds)
                              for token in (before, after)] for font in self.fonts])
            if item["face"] not in (0, 1):
                raise ValueError("Invalid page font")
            edit.update(box=list(item["box"]), face=item["face"], original=before, proposed=after,
                        scores=fits[:, :, 0].tolist(), fixed=fits[:, :, 1].tolist())
        return edits


def accept(edit, method=MAIN):
    if method not in METHODS:
        raise ValueError("Unknown font check")
    if "scores" not in edit:
        return method != "strict"
    scores = np.asarray(edit["fixed" if method == "center" else "scores"], dtype=float)
    if (scores.shape != (4, 2) or not np.isfinite(scores).all() or scores.min() < 0
            or scores.max() > 1.00001):
        raise ValueError("Invalid similarities")
    if method == "first_two":
        scores = scores[:2]
    if method == "last_two":
        scores = scores[2:]
    threshold = {"weak": .88, "high": .92, "all_sizes": 0.}.get(method, .90)
    if scores.max() < threshold:
        return method != "strict"
    if method == "vote":
        return int((scores[:, 1] > scores[:, 0]).sum()) > len(scores)//2
    old, new = scores.max(0)
    if method in ("free_face", "all_sizes", "last_two", "invert"):
        return bool(new < old if method == "invert" else new > old)
    # A disagreement confined to the already selected font can reflect a difference of pose.
    # Require the rival font to improve on both letters under the page font and on the
    # proposed letter under any font. Small differences do not override an earlier edit.
    face = edit["face"]
    if face not in (0, 1):
        raise ValueError("Invalid page font")
    competitor = new if method == "margin_only" else max(new, scores[face].max())
    margin = {"different": 0., "sensitive": .005, "tolerant": .02}.get(method, .01)
    return bool(old <= competitor+margin)


def select(original, proposed, evidence, method=MAIN):
    if [{k: e[k] for k in ("index", "old", "new")} for e in evidence] != print_support.edits(original, proposed):
        raise ValueError("Missing, duplicated or stale change")
    if method not in METHODS:
        raise ValueError("Invalid selection")
    return [e for e in evidence if accept(e, method)]

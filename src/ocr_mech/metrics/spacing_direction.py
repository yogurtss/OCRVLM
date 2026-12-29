"""Probe the direction of spacing effects with the same ink near or away from one letter."""

from __future__ import annotations

from collections import Counter
from statistics import fmean
from math import ceil, floor

import numpy as np
from PIL import Image, ImageDraw

from . import neighbor_spacing as base
from .paired_blocks import exchange, holm


TILES = ("tight", "local", "remote")
FIELDS = ("first", "word", "x_mass", "o_mass")
# The first two and second two contrasts differ only in the sign on words with a narrow X.
PRIMARY = ("compressed_first", "compressed_width", "local_first", "local_width",
           "local_word", "local_word_width", "specific_first", "specific_word")
RENDER = "gray14"


def direction(record):
    left, letters, right = base.changed(record)
    if min(len(left), len(right)) < 2 or not base.large(record):
        raise ValueError("Need two full flanks of a w/v or m/n substitution")
    return 1 if letters["X"] in ("w", "m") else -1


def shifts(count, disputed, group):
    """The two outside letters move equally far in either intervention."""
    if not 2 <= disputed < count-2 or group not in TILES:
        raise ValueError("Cannot move a complete flank")
    if group == "tight":
        return [0]*count
    keep = 1 if group == "remote" else 0
    return [-1 if i < disputed-keep else 1 if i > disputed+keep else 0 for i in range(count)]


def tile_views(record, font):
    """Use the font's own advances, rounded to pixels. Reuse each glyph patch byte for byte."""
    direction(record)
    layout = base.printout
    scale = layout.SCALE
    size = layout.RENDER[RENDER][0]
    if font.size != scale*size:
        raise ValueError("Mismatched type size")
    layout.validate(record)
    left, _, _ = base.changed(record)
    position = len(left)
    forms = dict(zip(base.KEYS, (record[f] for f in layout.FORMS), strict=True))
    spans = {k: [round(font.getlength(c)/scale) for c in word] for k, word in forms.items()}
    width = max(map(sum, spans.values()))+2
    target, = [i for i, line in enumerate(record["lines"]) if "{}" in line]
    a, b = record["lines"][target].split("{}")
    offset = size+ceil(font.getlength(a)/scale)
    right = offset+width
    full = max(right+ceil(font.getlength(b)/scale)+size, max(
        2*size+ceil(font.getlength(s)/scale) for s in record["lines"]))
    height = 6*size
    bg = Image.new("L", (full*scale, height*scale), 255)
    brush = ImageDraw.Draw(bg)
    for i, text in enumerate(record["lines"]):
        y = round((1.75+1.5*i)*size*scale)
        if i == target:
            base_y = y
            brush.text((size*scale, y), a, fill=0, font=font, anchor="ls")
            brush.text((right*scale, y), b, fill=0, font=font, anchor="ls")
        else:
            brush.text((size*scale, y), text, fill=0, font=font, anchor="ls")
    canvas = np.asarray(layout.raster(bg, False))
    y0 = floor(base_y/scale-size)
    y1 = ceil(base_y/scale+0.4*size)
    if canvas[y0:y1, offset:right].min() != 255:
        raise ValueError("Another word has ink in the tile region")
    tiles = {}
    for c in set("".join(forms.values())):
        n = round(font.getlength(c)/scale)
        patch = Image.new("L", (n*scale, scale*height), 255)
        ImageDraw.Draw(patch).text((0, base_y), c, fill=0, font=font, anchor="ls")
        tiles[c] = np.asarray(layout.raster(patch, False))[y0:y1]
        if tiles[c].min() >= 200:
            raise ValueError("Invisible glyph")
    images, segments = {}, {}
    for key, word in forms.items():
        start = offset+(width-sum(spans[key]))//2
        for group in TILES:
            name = group+"_"+key
            out = canvas.copy()
            pieces = []
            x = start
            for c, n, shift in zip(word, spans[key], shifts(len(word), position, group), strict=True):
                lo, hi = x+shift, x+shift+n
                if lo < offset or hi > right or (pieces and lo < pieces[-1][1]):
                    raise ValueError("Clipped or overlapping glyphs")
                out[y0:y1, lo:hi] = tiles[c]
                pieces.append([lo, hi])
                x += n
            images[name] = Image.fromarray(out)
            segments[name] = pieces
    box = [offset, y0, right, y1]
    verify(images, box, segments, position)
    return images, dict(box=box, tiles=segments, position=position)


def verify(images, box, tiles, position):
    expected = {t+"_"+k for t in TILES for k in base.KEYS}
    if images.keys() != expected or tiles.keys() != expected:
        raise ValueError("Incomplete paired spacing images")
    a, b, c, d = box
    outside = None
    for k in base.KEYS:
        name = "tight_"+k
        prior = np.asarray(images[name])
        chunks = tiles[name]
        for label in TILES:
            dest = label+"_"+k
            current = np.array(images[dest])
            if current.shape != prior.shape or int(prior.sum()) != int(current.sum()):
                raise ValueError("Different amount of ink")
            for step, (left, right), (x, y) in zip(shifts(len(chunks), position, label), chunks, tiles[dest], strict=True):
                if (x-left, y-right) != (step, step) or not np.array_equal(
                        prior[b:d, left:right], current[b:d, x:y]):
                    raise ValueError("The spacing intervention changed a letter")
            current[b:d, a:c] = 255
            if outside is None:
                outside = current
            if not np.array_equal(outside, current):
                raise ValueError("Context changed")


def contrast(values, sense):
    """Output a positive effect when extra space favors X, or the wider spelling for *_width."""
    if sense not in (-1, 1):
        raise ValueError("Missing width orientation")
    out = {}
    for field in FIELDS:
        native = {k: v[field] for k, v in values.items() if "_" not in k}
        wide, narrow = (("X", "O") if sense == 1 else ("O", "X"))
        out["compressed_"+field] = fmean(native[g+wide+s]-native[g+narrow+s]
                                         for g in base.KEYS for s in ("0", "1"))
        for method, start, end in (("local", "tight", "local"), ("remote", "tight", "remote"),
                                   ("specific", "remote", "local")):
            diff = {g: values[end+"_"+g][field]-values[start+"_"+g][field] for g in base.KEYS}
            out[method+"_"+field] = fmean(diff.values())
            if field in ("word", "first"):
                for g, effect in diff.items():
                    out[method+"_"+field+"_"+g] = effect
    for step, key in (("compressed", "compressed_first"), ("local", "local_first"),
                      ("local_word", "local_word")):
        out[step+"_width"] = sense*out[key]
    return out


def aggregate(rows, faces, seed):
    if len(faces) != 2 or len(rows) != 64:
        raise ValueError("Incomplete font assignment")
    by_key = {(r["page"], r["face"]): r for r in rows}
    if by_key.keys() != {(i, face) for i in range(32) for face in faces}:
        raise ValueError("Missing text or font")
    terms = rows[0]["effects"].keys()
    if any(r["effects"].keys() != terms for r in rows):
        raise ValueError("Missing endpoint")
    sign = {}
    for i in range(32):
        sign[i], = {by_key[i, face]["direction"] for face in faces}
    if Counter(sign.values()) != {-1: 16, 1: 16}:
        raise ValueError("Unbalanced directions")
    for group in ("all", "narrow_X", "wide_X", *faces):
        indices = [i for i in range(32) if group not in ("narrow_X", "wide_X")
                   or (sign[i] > 0) == (group == "wide_X")]
        sources = (group,) if group in faces else faces
        for name in sorted(terms):
            values = np.array([fmean(by_key[i, f]["effects"][name] for f in sources) for i in indices])
            if not np.isfinite(values).all():
                raise ValueError("Non-finite evidence")
            n = len(indices)
            points = np.random.default_rng(seed).integers(n, size=(10000, n))
            low, high = np.quantile(values[points].mean(1), [0.025, 0.975])
            positive, negative = int((values > 0).sum()), int((values < 0).sum())
            tests = [int(np.sign(x)) for x in values]
            yield dict(subset=group, term=name, primary=group == "all" and name in PRIMARY,
                       n=n, positive=positive, negative=negative, ties=n-positive-negative,
                       mean=float(values.mean()), median=float(np.median(values)),
                       ci_low=float(low), ci_high=float(high), sign_p=float(exchange(tests)))


def adjusted(rows, models):
    took = [r for r in rows if r["primary"]]
    if len(took) != len(models)*len(PRIMARY) or {(r["model"], r["term"]) for r in took} != {
            (m, k) for m in models for k in PRIMARY}:
        raise ValueError("Different comparison family")
    for r, value in zip(took, holm([r["sign_p"] for r in took]), strict=True):
        r["p_holm"] = float(value)
    return rows

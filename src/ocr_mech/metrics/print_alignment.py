"""Align the words already transcribed by a frozen reader to ordered, nonoverlapping ink spans."""

from __future__ import annotations

from bisect import bisect_right
from functools import lru_cache
import re

import numpy as np
from PIL import ImageFont
from scipy.ndimage import gaussian_filter, map_coordinates

from . import glyph_neighbors as glyphs, letter_templates as letters


ROWS = (np.arange(-9, 3)+.5)/12
COLUMNS = (np.arange(64)+.5)/64
MAX_SITES = 1024


def gutter(ink):
    h, w = ink.shape
    gaps = glyphs._runs(ink[:, w//3:2*w//3].sum(0) <= .03*h, 1)
    if gaps:
        a, b = max(gaps, key=lambda p: p[1]-p[0])
        if b-a >= max(6, w*.013):
            return (a+b)//2+w//3
    return None


def lines(ink, split):
    w = ink.shape[1]
    boundaries = (0, split, w) if split else (0, w)
    for left, right in zip(boundaries, boundaries[1:]):
        panel = ink[:, left:right]
        dark = panel > .4
        dark[:, dark.mean(0) > .87] = False
        for a, b in glyphs._runs(dark.sum(1) >= max(1, round(panel.shape[1]/180)), 1, 5):
            if b-a > min(72, panel.shape[1]*.15):
                continue
            level = panel[a:b].sum(1)
            start = round(.58*(b-a))
            jumps = level-np.r_[level[1:], 0]
            base = a+1+start+int(np.argmax(jumps[start:]))
            yield a, b, base, left, dark[a:b].any(0)


def letters_at(pairs, em, advances):
    points = []
    for token, (lft, top, right, bottom, base) in pairs:
        text = token[0]
        if not 3 <= len(text) <= 45 or not re.fullmatch(r"[a-zA-Z.,;()!:'?\[\]-]+", text):
            continue
        word = text.strip('.,()-:;?"![]{}').lower()
        widths = np.array([advances(c) for c in text])
        unit = (right-lft+.045*em)/sum(widths)
        centers = (lft+right)/2+(np.cumsum(widths)-.5*widths-.5*sum(widths))*unit
        for i, char in enumerate(text):
            if char in letters.ABC:
                points.append(glyphs.Site(token.start()+i, text, word, char, centers[i],
                                          base, (lft, top, right, bottom)))
    return points


def hypotheses(pixels, words, advance, panels):
    # Include the original width-based alignment amongst the possible starting points.
    text = words[0].string
    initial, em = glyphs.layout(pixels, text, advance)
    if initial:
        yield "width", initial, em
    widths = np.array([advance(m[0]) for m in words])
    for split, rows in panels:
        if not 1 <= len(rows) <= 45:
            continue
        extent = sum(np.ptp(np.flatnonzero(mask))+1 for *_, mask in rows)
        height = float(np.median([b-a for a, b, *_ in rows]))
        scale = extent/(widths.sum()+advance(" ")*(len(words)-1)+.01)
        for gap in sorted({2, 3, round(height*.34)}):
            boxes = [(int(i+d), y, int(j+d), t, base) for y, t, base, d, mask in rows
                     for i, j in glyphs._runs(mask, gap)]
            if not 1 <= len(boxes) <= 225:
                continue
            for i, s in enumerate([scale, height*1.17]):
                if i and abs(scale-s) < .05*s:
                    continue
                _, pairs, size = glyphs._fit(boxes, widths, s)
                if size >= 6:
                    key = ("column" if split else "line")+f"_{gap}_{i}"
                    yield key, [(words[j], box) for box, j in pairs], size


def assess(pixels, pairs, em, font):
    """Score the transcript letters only, with limits on the influence of any one match."""
    sites = letters_at(pairs, em, font.advances)
    if not 10 <= len(sites) <= MAX_SITES:
        return None
    known = [letters.ABC.index(p.symbol) for p in sites]
    samples = letters.sample(pixels, sites, em)
    targets = font.templates[:, known, :].transpose(1, 2, 0)
    values = (samples @ targets).max(1)
    scores = np.clip(values-.86, -.025, .14).sum(0)
    best = int(scores.argmax())
    return float(scores[best]), best


def candidate_spans(rows):
    """Each physical interval can appear once, even when several gap choices propose it."""
    seen = {}
    for row, (a, b, base, d, mask) in enumerate(rows):
        for gap in range(1, 8):
            for i, j in glyphs._runs(mask, gap):
                if j-i >= 4:
                    left, right = d+int(i), d+int(j)
                    seen[row, right, left] = (left, a, right, b, base)
    ends = sorted(seen)
    keys = [(row, right) for row, right, _ in ends]
    prev = [bisect_right(keys, (row, left)) for row, _, left in ends]
    return [seen[k] for k in ends], prev


def align(weights, predecessors):
    """Maximum-weight ordered matches. Either side can be skipped for zero reward."""
    n, m = weights.shape
    pred = np.asarray(predecessors, dtype=int)
    if (pred.shape != (m,) or (pred < 0).any() or (pred > np.arange(m)).any()
            or not np.isfinite(weights).all()):
        raise ValueError("Invalid matching intervals or scores")
    dp = np.zeros((n+1, m+1), dtype=np.float64)
    for i in range(n):
        dp[i+1, 1:] = np.maximum.accumulate(np.maximum(dp[i, 1:], dp[i, pred]+weights[i]))
    hits = []
    i, j = n, m
    while i and j:
        if dp[i, j] == dp[i, j-1]:
            j -= 1
        elif dp[i, j] == dp[i-1, j]:
            i -= 1
        else:
            hits.append((i-1, j-1))
            i, j = i-1, int(pred[j-1])
    return float(dp[-1, -1]), hits[::-1]


def sample(ink, box, em, size):
    left, _, right, _, base = box
    scale, shift = letters.SIZES[size]
    y = (ROWS-shift)*em*scale+base-.5
    x = (left+COLUMNS*(right-left))*3-.5
    return map_coordinates(ink, np.broadcast_arrays(y[:, None], x), order=1)


def stencil(font, token):
    mask, (_, dy) = font.getmask2(token, mode="L", anchor="ls")
    padded = np.pad(np.array(mask, dtype=np.float32).reshape(mask.size[::-1])/255, 8)
    pixels = gaussian_filter(padded, sigma=1.6)
    columns = np.flatnonzero(pixels.max(0) > .35)
    if not len(columns):
        return np.zeros((len(ROWS), len(COLUMNS)), dtype=np.float32)
    y = ROWS*60+8-dy-.5
    x = columns[0]+(columns[-1]-columns[0]+1)*COLUMNS-.5
    return map_coordinates(pixels, np.broadcast_arrays(y[:, None], x), order=1)


def describe(views):
    grid = np.asarray(views)

    def unit(values):
        v = values.reshape(len(values), -1)
        return v/np.maximum(.00001, np.linalg.norm(v, axis=-1, keepdims=True))

    blurred = gaussian_filter(grid, (0., .6, 1.4))
    return np.concatenate([unit(grid), unit(blurred)], 1)/np.float32(np.sqrt(2))


class Alignment:
    """Select one typeface, scale and orientation of the page, then refine word positions."""

    def __init__(self, paths):
        self.banks = [letters.Templates(p) for p in paths]
        self.rasters = [ImageFont.truetype(str(p), 60) for p in paths]
        self.render = lru_cache(maxsize=4096)(stencil)

    def estimate(self, pixels, text):
        words = list(re.finditer(r"\S+", text))
        h, w, channels = pixels.shape
        if channels != 3 or min(h, w) < 6 or w < 72 or not 5 <= len(words) <= 225:
            return None
        ink = 1.-pixels.mean(2, dtype=np.float32)/255
        if (ink > .35).mean() > .4:
            return None
        split = gutter(ink > .4)
        panels = [(s, list(lines(ink, s))) for s in ([None, split] if split else [None])]
        best, value = None, -np.inf
        for face, font in enumerate(self.banks):
            for route, pairs, em in hypotheses(pixels, words, font.advances, panels):
                if not 6 < em <= 42:
                    continue
                result = assess(pixels, pairs, em, font)
                if result is not None and result[0] > value:
                    value, size = result
                    best = face, route, pairs, em, size
        if best is None:
            return None
        face, route, pairs, em, size = best
        tokens = [tok for tok in words if 2 <= len(tok[0]) <= 48 and tok[0].isascii() and tok[0].isprintable()]
        if len(tokens) < 3:
            return None
        ink = 1.-pixels.astype(np.float32).reshape(h, -1)/255
        glyphs = describe([self.render(self.rasters[face], t[0]) for t in tokens])
        widths = np.array([self.banks[face].advances(t[0]) for t in tokens])
        choices = []
        for split, rows in panels:
            if not 1 <= len(rows) <= 45:
                continue
            boxes, prev = candidate_spans(rows)
            if not 1 <= len(boxes) <= 600:
                continue
            images = describe([sample(ink, b, em, size) for b in boxes])
            error = np.abs(widths[:, None]*em-np.array([right-left+.045*em for left, _, right, _, _ in boxes]))
            cost = glyphs @ images.T-.60-.05*error/(1+.045*em*widths[:, None])
            cost[error > .45*em+.10*em*widths[:, None]] = -1.
            score, matched = align(cost, prev)
            choices.append((score, [(tokens[j], boxes[k]) for j, k in matched], split))
        if not choices:
            return None
        score, registered, split = max(choices, key=lambda row: row[0])
        layout = dict(face=face, em=em, size=size, initial=route, initial_score=value, score=score,
                      gutter=split, coarse=len(pairs), matched=len(registered))
        return layout, pairs, registered

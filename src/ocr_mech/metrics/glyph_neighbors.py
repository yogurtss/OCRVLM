"""Locate lowercase letters in a transcript and score matches in other words on the same image."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import re

import numpy as np
from PIL import ImageFont
from scipy.ndimage import map_coordinates


class Advances:
    """Use the local font only for width estimates. No rasterized letter is used as a reference."""

    def __init__(self, path):
        font = ImageFont.truetype(str(path), size=100)
        self.units = {chr(i): font.getlength(chr(i))/100 for i in range(32, 127)}

    def __call__(self, text):
        return sum(self.units.get(c, 1.) for c in text)


@dataclass(frozen=True)
class Site:
    index: int
    token: str
    word: str
    symbol: str
    x: float
    baseline: int
    rect: tuple[int, int, int, int]


def _runs(mask, gap, minimum=1):
    indices = np.flatnonzero(mask)
    cuts = np.flatnonzero(np.diff(indices) > gap) + 1
    return [(int(g[0]), int(g[-1])+1) for g in np.split(indices, cuts) if len(g) >= minimum]


def _columns(boxes, height):
    """Try reading the left column first if no inferred word crosses a wide gutter."""
    spans = sorted((b[0], b[2]) for b in boxes)
    right = spans[0][1]
    gaps = []
    for x, end in spans[1:]:
        gaps.append((x-right, x))
        right = max(right, end)
    if not gaps:
        return None
    width, split = max(gaps)
    if width < height/2:
        return None
    left = [b for b in boxes if b[2] <= split]
    right = [b for b in boxes if b[0] >= split]
    if min(len(left), len(right)) < 6 or left+right == boxes:
        return None
    return left+right


def _match(errors, skip=1.25):
    """Order-preserving matching by width. Both image and text positions can be skipped."""
    n, m = errors.shape
    dp = np.empty((n+1, m+1))
    dp[:, 0] = np.arange(n+1)*skip
    dp[0, :] = np.arange(m+1)*skip
    for i in range(n):
        for j in range(m):
            dp[i+1, j+1] = min(dp[i+1, j]+skip, dp[i, j+1]+skip, dp[i, j]+errors[i, j])
    pairs = []
    i, j = n, m
    while i and j:
        if dp[i, j] == dp[i-1, j-1]+errors[i-1, j-1]:
            i -= 1
            j -= 1
            pairs.append((i, j))
        elif dp[i, j] == dp[i-1, j]+skip:
            i -= 1
        else:
            j -= 1
    return -dp[n, m], pairs[::-1]


def _fit(boxes, expected, scale):
    sizes = np.array([b[2]-b[0] for b in boxes])
    for step in range(2):
        scales = (sizes[:, None]+.045*scale)/expected
        errors = np.abs(scales-scale)*expected/(1+.04*expected*scale)
        score, pairs = _match(errors)
        if not step:
            matched = [scales[i, j] for i, j in pairs if expected[j] > 1.2 and errors[i, j] < 1.6]
            if matched:
                scale = float(np.median(matched))
    return score, [(boxes[i], j) for i, j in pairs if errors[i, j] < 1.9], scale


def layout(pixels, text, advance):
    """Fit a shared pixels-per-em value, word positions and an approximate line baseline."""
    words = list(re.finditer(r"\S+", text))
    if not 4 <= len(words) <= 512 or not re.search(r"[a-zA-Z]{4}", text):
        return [], 0.
    ink = 1-pixels.mean(axis=2, dtype=np.float32)/255
    dark = ink > .35
    height, width = dark.shape
    if min(height, width) < 6 or dark.mean() > .4:
        return [], 0.
    dark[:, dark.mean(axis=0) > .90] = False
    rows, extent = [], 0
    for top, bottom in _runs(dark.sum(1) >= max(1, round(width/210)), 1, 5):
        if bottom-top > min(.12*width, 72):
            continue
        occupied = dark[top:bottom].any(0)
        x = np.flatnonzero(occupied)
        level = ink[top:bottom].sum(1)
        drops = level-np.r_[level[1:], 0]
        start = round((bottom-top)*.58)
        baseline = top+1+start+int(np.argmax(drops[start:]))
        extent += int(x[-1]-x[0]+1)
        rows.append((top, bottom, occupied, baseline))
    if not 1 <= len(rows) <= 32:
        return [], 0.
    expected = np.array([advance(w[0]) for w in words])
    if np.any(expected <= 0):
        return [], 0.
    ratio = extent/(expected.sum()+advance(" ")*(len(words)-1)+.01)
    mid = float(np.median([b-a for a, b, _, _ in rows]))
    scales = sorted({round(s, 1) for s in (min(1.6*mid, max(.8*mid, ratio)), mid*1.15, mid*1.32, mid)})
    best, placed, em = -np.inf, [], 0.
    for gap in sorted({max(2, round(.22*mid)), max(2, round(.30*mid))}):
        boxes = [(x, a, y, b, base) for a, b, mask, base in rows for x, y in _runs(mask, gap)]
        if not 1 <= len(boxes) <= 250:
            continue
        for order in (boxes, _columns(boxes, mid)):
            if not order:
                continue
            tried = []
            for s in scales:
                if any(abs(s-t) < .04*t for t in tried):
                    continue
                tried.append(s)
                score, pairs, size = _fit(order, expected, s)
                if score > best:
                    best, placed, em = score, [(words[j], b) for b, j in pairs], size
    return placed, em


def sites(pixels, text, advance):
    placed, em = layout(pixels, text, advance)
    values = []
    for match, (left, top, right, bottom, base) in placed:
        token = match[0]
        word = token.strip('.,()-:;?"![]{}')
        if not re.fullmatch("[A-Za-z]{2,}", word):
            continue
        widths = np.array([advance(c) for c in token])
        unit = (right-left+.045*em)/sum(widths)
        centers = (left+right)/2+(widths.cumsum()-.5*widths-.5*sum(widths))*unit
        for i, char in enumerate(token):
            if "a" <= char <= "z":
                values.append(Site(match.start()+i, token, word.lower(), char, float(centers[i]),
                                   base, (left, top, right, bottom)))
    return values, em


def _vectors(pixels, points, em):
    """Sample the RGB channels in order along x. Weight ink close to the proposed center more."""
    ink = 1.-pixels.astype(np.float32).reshape(pixels.shape[0], -1)/255
    centers = np.array([p.x for p in points])[:, None, None]
    base = np.array([p.baseline for p in points])[:, None, None]
    y, x = np.mgrid[-14:5, -6:7]
    coords = centers+x*.04*em
    rows = base+(y-.5)*em/20
    window = (.5+.5*np.cos(x*np.pi/8))**.5
    for offset in (0, -.10, -.05, .05, .10):
        patches = map_coordinates(ink, [rows-.5, (coords+offset*em)*3-.5], order=1)
        vectors = (patches*window).reshape(len(points), -1)
        vectors /= np.maximum(1e-5, np.linalg.norm(vectors, axis=1, keepdims=True))
        yield vectors.astype(np.float32)


def similarities(pixels, points, em):
    views = _vectors(pixels, points, em)
    center = next(views)
    scores = center @ center.T
    for other in views:
        np.maximum(scores, center @ other.T, out=scores)
    return np.clip((scores+scores.T)*.5, 0., 1.)


def evidence(points, sim, em, advance):
    """Exclude all copies of the query spelling. Estimate placement without its own letter."""
    if sim.shape != (len(points), len(points)) or not np.isfinite(sim).all() or em <= 0:
        raise ValueError("Invalid neighborhood")
    tags = np.array([p.word for p in points])
    labels = np.array([p.symbol for p in points])
    other = np.where(tags[:, None] == tags[None, :], -1., sim)
    own = np.where(labels[:, None] == labels[None, :], other, -1.).max(1)
    grouped = defaultdict(list)
    for j, ref in enumerate(points):
        grouped[ref.rect].append(j)
    confidence = np.zeros(len(points))
    for members in grouped.values():
        if len(members) >= 2:
            for j in members:
                confidence[j] = np.median([own[k] for k in members if j != k])
    # A donor also has to be consistent with the other letters in its word.
    other[:, confidence < .95] = -1.
    out = []
    for i, p in enumerate(points):
        if len(p.word) < 4 or confidence[i] < .95:
            continue
        order = np.argsort(-other[i], kind="stable")
        order = order[other[i, order] > 0]
        same = labels[order] == p.symbol
        if not same.any() or same.all():
            continue
        before = order[same][0]
        candidates = order[~same]
        first = candidates[0]
        if other[i, first] <= other[i, before]:
            continue
        letter = str(labels[first])
        agree = labels[candidates] == letter
        second = candidates[agree & (tags[candidates] != tags[first])]
        rest = candidates[~agree]
        margin = (p.rect[2]-p.rect[0])/em+.045-advance(p.token)
        out.append(dict(
            index=p.index, old=p.symbol, new=letter, box=list(p.rect), center=[p.x, p.baseline],
            fit=float(confidence[i]), native=float(other[i, before]),
            best=float(other[i, first]), next=float(other[i, second[0]]) if second.size else 0.,
            different=float(other[i, rest[0]]) if rest.size else 0.,
            width_penalty=abs(margin+advance(p.symbol)-advance(letter))-abs(margin),
            references=[points[first].index, points[second[0]].index if second.size else None],
        ))
    return out


def examine(image, text, advance):
    pixels = np.asarray(image.convert("RGB"))
    points, em = sites(pixels, text, advance)
    if not 10 <= len(points) <= 1024:
        return [], []
    return points, evidence(points, similarities(pixels, points, em), em, advance)

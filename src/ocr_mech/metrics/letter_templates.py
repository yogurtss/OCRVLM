"""Ask a local font and the other words in the same image about individual lowercase letters."""

from __future__ import annotations

from collections import defaultdict
from itertools import product
import string

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, map_coordinates

from . import glyph_neighbors, letter_geometry


ABC = string.ascii_lowercase
PRIMARY = "templates"
CONTROLS = ("type_only", "page_only", "no_vote", "no_extent", "fixed_size", "lower", "higher")
SIZES = tuple(product((.89, 1., 1.11), (-.035, 0., .035)))
CENTER = SIZES.index((1., 0.))
_Y, _X = np.mgrid[-10:4, -14:15]
_Y = (_Y+.5)/12
_X = _X/36
_WINDOW = np.sqrt(np.clip((.265-np.abs(_X))/.13, 0., 1.))


def unit_vectors(array):
    """Flatten the last two axes. A blank window has zero similarity to every letter."""
    shape = (*array.shape[:-2], -1)
    vectors = (array*_WINDOW).reshape(shape).astype(np.float32)
    vectors /= np.maximum(.00001, np.linalg.norm(vectors, axis=-1, keepdims=True))
    return vectors


def render(path):
    """Render one alphabet at a time, independent of the text or estimated letter positions."""
    font = ImageFont.truetype(str(path), 120)
    grids = np.empty((26, 155, 135), np.float32)
    for i, char in enumerate(ABC):
        tile = Image.new("L", (135, 155))
        ImageDraw.Draw(tile).text((67.5, 107.5), char, font=font, fill=255, anchor="ms")
        grids[i] = np.asarray(tile)/255
    smooth = gaussian_filter(grids, sigma=(0, 3.5, 3.3))
    bank = []
    for scale, shift in SIZES:
        rows = (_Y/scale+shift)*120+107
        cols = _X*120+67
        coords = np.broadcast_arrays(np.arange(26)[:, None, None], rows, cols)
        bank.append(map_coordinates(smooth, coords, order=1))
    vectors = unit_vectors(np.stack(bank))
    if not np.all(np.linalg.norm(vectors, axis=-1) > .99):
        raise ValueError("The selected font has an empty lowercase letter")
    return vectors


def sample(pixels, points, em):
    """Nine possible horizontal offsets around each estimated character center."""
    if pixels.ndim != 3 or pixels.shape[2] != 3 or not np.isfinite(em) or em <= 0:
        raise ValueError("Expected RGB pixels and a positive scale")
    ink = 1.-pixels.astype(np.float32).reshape(pixels.shape[0], -1)/255
    center = np.array([p.x for p in points])[:, None, None, None]
    baseline = np.array([p.baseline for p in points])[:, None, None, None]
    dx = np.arange(-4, 5)[None, :, None, None]/36
    cols = (center+(_X+dx)*em)*3-.5
    rows = baseline+_Y*em-.5
    return unit_vectors(map_coordinates(ink, np.broadcast_arrays(rows, cols), order=1))


def align(samples, bank, original):
    """Select one size/vertical offset for the paragraph by its median match to the output."""
    n, shifts, dim = samples.shape
    if bank.shape != (len(SIZES), 26, dim) or n != len(original) or n == 0:
        raise ValueError("Inconsistent letter windows")
    scores = samples.reshape(-1, dim) @ bank.reshape(-1, dim).T
    values = scores.reshape(n, shifts, len(SIZES), 26).max(1)
    known = values[np.arange(n), :, original]
    fit = np.median(known, axis=0)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite template scores")
    return np.clip(values, 0., 1.), np.clip(fit, 0., 1.), int(np.argmax(fit))


def extent(bank, old, new, discrepancy):
    """Ignore narrow letters. Large changes must also explain the observed whole-word width."""
    if any(bank[c][0] < 40 or not letter_geometry.compare(bank, c, "x")["runs"]
           for c in (old, new)):
        return False
    shift = (bank[old][0]-bank[new][0])/100.
    if letter_geometry.compare(bank, old, new)["shape"]:
        return True
    return abs(discrepancy+shift) < abs(discrepancy)-abs(shift)/2


def keep(e, method):
    if method not in (PRIMARY, *CONTROLS):
        raise ValueError("Unknown letter check")
    floor = {"lower": .88, "higher": .92}.get(method, .90)
    typed = (min(e["page_fit"], e["best"]) >= floor
             and 1-e["best"] < .8*(1-e["runner_up"]))
    witness = (e["same_page"] >= floor and e["same_page"] > e["rival"])
    return ((method == "no_vote" or 2*e["votes"] > e["others"])
            and (method == "no_extent" or e["extent"])
            and (method == "page_only" or typed)
            and (method == "type_only" or witness))


def evidence(points, sims, estimates, fit, chosen, advances, bank, em, *, controls=False):
    """Use one fixed set of point coordinates to evaluate every rule."""
    count = len(points)
    if (sims.shape != (count, count) or not np.isfinite(sims).all() or
            len({p.index for p in points}) != count or estimates.shape != (count, len(SIZES), 26)):
        raise ValueError("Inconsistent letter references")
    labels = np.array([p.symbol for p in points])
    words = np.array([p.word for p in points])
    similarity = np.where(words[:, None] != words[None, :], sims, -1.)
    own = np.where(labels[:, None] == labels[None, :], similarity, -1.).max(1)
    diff = np.where(labels[:, None] != labels[None, :], similarity, -1.).max(1)
    agrees = (own > diff) & (own > .95)
    members = defaultdict(list)
    for i, p in enumerate(points):
        members[p.rect].append(i)
    policies = (PRIMARY, *CONTROLS) if controls else (PRIMARY,)
    accepted = {name: [] for name in policies}
    for i, p in enumerate(points):
        if len(p.word) < 3:
            continue
        others = [j for j in members[p.rect] if i != j]
        if not others:
            continue
        discrepancy = (p.rect[2]-p.rect[0])/em+.045-advances(p.token)
        voting = int(agrees[others].sum())
        pairs = {(chosen, ABC[int(estimates[i, chosen].argmax())])}
        if controls:
            pairs.add((CENTER, ABC[int(estimates[i, CENTER].argmax())]))
            pairs.add((chosen, str(labels[similarity[i].argmax()])))
        for size, candidate in sorted(pairs):
            if candidate == p.symbol:
                continue
            scores = estimates[i, size]
            letter = ABC.index(candidate)
            matching = labels == candidate
            donors = np.where(matching, similarity[i], -1.)
            j = int(donors.argmax())
            item = dict(
                index=p.index, old=p.symbol, new=candidate, box=list(p.rect), size=size,
                page_fit=float(fit[size]), best=float(scores[letter]),
                runner_up=float(np.delete(scores, letter).max()),
                current=float(scores[ABC.index(p.symbol)]), votes=voting, others=len(others),
                same_page=float(donors[j]), rival=float(similarity[i, ~matching].max(initial=-1.)),
                reference=points[j].index if donors[j] >= 0 else None,
                discrepancy=discrepancy, extent=extent(bank, p.symbol, candidate, discrepancy),
            )
            for name in policies:
                if size == (CENTER if name == "fixed_size" else chosen) and keep(item, name):
                    accepted[name].append(item)
    return accepted


class Templates:
    def __init__(self, path):
        self.templates = render(path)
        self.geometry = letter_geometry.alphabet(path)
        self.advances = glyph_neighbors.Advances(path)

    def propose(self, image, before, *, controls=False):
        pixels = np.asarray(image.convert("RGB"))
        points, em = glyph_neighbors.sites(pixels, before, self.advances)
        if not 10 <= len(points) <= 1024:
            return {name: [] for name in ((PRIMARY, *CONTROLS) if controls else (PRIMARY,))}
        values, fits, selected = align(
            sample(pixels, points, em), self.templates, [ABC.index(p.symbol) for p in points],
        )
        return evidence(
            points, glyph_neighbors.similarities(pixels, points, em), values, fits, selected,
            self.advances, self.geometry, em, controls=controls,
        )

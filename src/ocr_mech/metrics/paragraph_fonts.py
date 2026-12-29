"""Score local typefaces using the other spellings in one OCR result."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from . import glyph_neighbors, letter_templates


REFERENCE = "times.ttf"
FACES = (REFERENCE, "georgia.ttf", "calibri.ttf", "consola.ttf", "arial.ttf", "cambria.ttc", "cour.ttf")
MINIMUM = 10


def by_word(pixels, source, templates):
    """For each spelling, sum the match to its claimed letters at all nine vertical settings."""
    sites, em = glyph_neighbors.sites(pixels, source, templates.advances)
    if not MINIMUM <= len(sites) <= 1024:
        return {}
    letters = [letter_templates.ABC.index(p.symbol) for p in sites]
    grid = templates.templates[:, letters, :].transpose(1, 2, 0)
    values = np.empty((len(sites), len(letter_templates.SIZES)))
    for start in range(0, len(sites), 128):
        block = slice(start, start+128)
        samples = letter_templates.sample(pixels, sites[block], em)
        values[block] = (samples @ grid[block]).max(1)
    groups = defaultdict(list)
    for i, site in enumerate(sites):
        groups[site.word].append(i)
    return {word: (len(indices), values[indices].sum(0)) for word, indices in groups.items()}


def scores(records):
    """One full row, then one row excluding each distinct spelling (including repetitions)."""
    if REFERENCE not in records or len(records) < 2:
        raise ValueError("Expected a fallback and a different typeface")
    names = tuple(records)
    words = sorted(set().union(*(r.keys() for r in records.values())))
    shape = (len(words)+1, len(records))
    n = np.zeros(shape, dtype=np.int64)
    totals = np.zeros((*shape, len(letter_templates.SIZES)), dtype=np.float64)
    for j, by_name in enumerate(records.values()):
        for i, word in enumerate(words, 1):
            if word not in by_name:
                continue
            count, v = by_name[word]
            if (count < 1 or np.shape(v) != (len(letter_templates.SIZES),)
                    or not np.isfinite(v).all() or np.max(v) > count+.001):
                raise ValueError("Invalid word support")
            n[i, j], totals[i, j] = count, v
    n[0] = n.sum(0)
    totals[0] = totals.sum(0)
    n[1:] = n[0]-n[1:]
    totals[1:] = totals[0]-totals[1:]
    # Every face has the same denominator. An unaligned letter contributes zero.
    points = np.where(n >= MINIMUM, totals.max(2), 0.)
    return names, points, n


def choose(names, points, counts, *, omit=()):
    if (points.shape != counts.shape or points.ndim != 2 or not len(points)
            or points.shape[1] != len(names) or len(set(names)) != len(names)
            or REFERENCE not in names or not np.isfinite(points).all()
            or REFERENCE in omit or set(omit) - set(names)):
        raise ValueError("Inconsistent font comparison")
    use = [i for i, name in enumerate(names) if name not in omit]
    if len(use) < 2:
        raise ValueError("Need at least two fonts after removal")
    ranking = np.argsort(points[:, use], axis=1)
    best, second = [np.array(use)[ranking[:, k]] for k in (-1, -2)]
    margin = (points[np.arange(len(points)), best]-points[np.arange(len(points)), second])
    valid = margin > 1e-5
    top = names[best[0]] if valid[0] else REFERENCE
    dissent = int(np.count_nonzero((best[1:] != best[0]) | ~valid[1:]))
    consistent = bool(valid[0] and not dissent and len(points) > 1)
    return dict(pooled=top, stable=top if consistent else REFERENCE,
                assured=consistent, dissent=dissent, spellings=len(points)-1,
                margin=float(margin[0]), minimum=float(margin.min()),
                coverage={names[j]: int(counts[0, j]) for j in use},
                sums={names[j]: float(points[0, j]) for j in use})


def estimate(image, source, banks):
    pixels = np.asarray(image.convert("RGB"))
    records = {name: by_word(pixels, source, bank) for name, bank in banks.items()}
    return scores(records)

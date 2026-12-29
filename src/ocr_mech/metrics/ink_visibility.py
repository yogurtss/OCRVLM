"""Relate geometric exposure to transcribed neighbor text without using labels for alignment."""

from __future__ import annotations

from collections import defaultdict

import numpy as np


def visibility(source, shape, affine, margin):
    """Area and ink share mapped onto the target. Coordinates refer to pixel centres."""
    source = np.asarray(source)
    matrix = np.asarray(affine, dtype=float)
    if (
        source.ndim != 2
        or source.dtype != np.uint8
        or matrix.shape != (2, 3)
        or not np.isfinite(matrix).all()
        or not 0 <= margin < 0.5
        or min(shape) <= 0
    ):
        raise ValueError("Invalid grayscale image or registration")
    h, w = source.shape
    y = np.arange(h)
    keep = ((y + 0.5) / h >= margin) & ((y + 0.5) / h <= 1 - margin)
    x = np.arange(w)[None, :]
    pos = y[keep, None]
    inside = np.ones((len(pos), w), dtype=bool)
    for (u, v, offset), limit in zip(matrix, shape[::-1], strict=True):
        projected = u * x + v * pos + offset
        inside &= (projected >= -0.5) & (projected < limit - 0.5)
    weight = 255 - source[keep]
    if not weight.sum():
        raise ValueError("Empty central band")
    return dict(area=float(inside.mean()), ink=float(weight[inside].sum() / weight.sum()))


def high_low(groups, high, hit, draws=10000):
    """Resample file blocks jointly across strata. Return proportions on their native scale."""
    blocks = defaultdict(lambda: np.zeros(4))
    for group, upper, y in zip(groups, high, hit, strict=True):
        blocks[group] += np.array([y, 1, 0, 0] if upper else [0, 0, y, 1])
    if not blocks or draws < 1:
        raise ValueError("No registered relationships")
    counts = np.stack([blocks[g] for g in sorted(blocks)])
    hits_hi, n_hi, hits_lo, n_lo = counts.sum(0)
    sizes = dict(n_high=int(n_hi), n_low=int(n_lo), hit_high=int(hits_hi), hit_low=int(hits_lo))
    if min(n_hi, n_lo) == 0:
        return dict(**sizes, valid=0, difference=None, low=None, high=None)
    rng = np.random.default_rng(20261230)
    values = []
    for i in range(0, draws, 512):
        indices = rng.integers(len(blocks), size=(min(draws - i, 512), len(blocks)))
        a, b, c, d = counts[indices].sum(axis=1).T
        ok = (b > 0) & (d > 0)
        values.extend(a[ok] / b[ok] - c[ok] / d[ok])
    if not values:
        raise ValueError("No valid samples")
    low, upper = np.quantile(values, [0.025, 0.975])
    return dict(
        **sizes,
        valid=len(values),
        difference=hits_hi / n_hi - hits_lo / n_lo,
        low=float(low),
        high=float(upper),
    )


def stratify(data):
    groups = [r["group"] for r in data]
    shares = np.array([r["value"] for r in data])
    if not data or not np.isfinite(shares).all() or np.any((shares < 0) | (shares > 1)):
        raise ValueError("Need finite exposure shares")
    bucket = np.searchsorted([0.1, 0.25, 0.5], shares, side="left")
    contrast = high_low(groups, shares > 0.25, [r["donor"] for r in data])
    for j, label in enumerate(("0-10", "10-25", "25-50", "50-100", "all")):
        chosen = (
            data if label == "all" else [r for r, b in zip(data, bucket, strict=True) if b == j]
        )
        if not chosen:
            continue
        yield dict(
            bin=label,
            n=len(chosen),
            groups=len({r["group"] for r in chosen}),
            **{k: sum(r[k] for r in chosen) for k in ("target", "donor", "control")},
            **(contrast if label == "all" else {}),
        )

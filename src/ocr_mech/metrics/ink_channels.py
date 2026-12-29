"""A post-hoc pixel control that holds the sum of the three channels fixed everywhere."""

from __future__ import annotations

import numpy as np


VIEWS = ("rgb", "neutral", "reverse", "alternate")


def _check(a):
    if a.ndim != 3 or a.shape[2] != 3 or a.dtype != np.uint8 or not min(a.shape):
        raise ValueError("Expected a nonempty 8-bit RGB image")


def orientation(pixels):
    """Cosine without centering. Pair each horizontal edge with the pixel on its right."""
    _check(pixels)
    data = pixels.astype(np.float64)
    edge = np.diff(data.mean(axis=2), axis=1)
    color = data[:, 1:, 2] - data[:, 1:, 0]
    norm = (np.sum(edge**2) * np.sum(color**2)) ** .5
    return float(np.sum(edge*color)/norm) if norm else 0.


def transform(pixels, name):
    _check(pixels)
    out = pixels.copy()
    if name == "neutral":
        total = pixels.sum(axis=2, dtype=np.uint16)
        v = (total+1)//3
        out[..., 0] = out[..., 2] = v
        out[..., 1] = total-2*v
    elif name == "reverse":
        out[:] = pixels[:, :, ::-1]
    elif name == "alternate":
        out[1::2] = pixels[1::2, :, ::-1]
    elif name != "rgb":
        raise ValueError("Unknown channel intervention")
    return out

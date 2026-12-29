"""Exchange the left and right regions of one actual line margin independently."""

import numpy as np
from PIL import Image

from .margin_exchange import conditions, reversed_rows


ORDERS = ("aa", "ab", "ba", "bb")
VIEWS = (*ORDERS, *("mirror_" + key for key in ORDERS), "blank", "repeat")


def crossed(host, target, donor, source):
    """Keep both endpoints bit-exact and reflect only *within* each half of each row."""
    images, _ = conditions(host, target, donor, source)
    a = np.asarray(images["original"])
    b = np.asarray(images["swapped"])
    mask = target.mask()
    left = mask & (np.arange(target.width) < target.width // 2)
    right = mask & ~left
    if not left.any() or not right.any():
        raise ValueError("Expected a margin on both sides")
    out = {}
    for key in ORDERS:
        pixels = a.copy()
        for region, value in zip((left, right), key, strict=True):
            if value == "b":
                pixels[region] = b[region]
        mirrored = reversed_rows(reversed_rows(pixels, left), right)
        out[key] = Image.fromarray(pixels)
        out["mirror_" + key] = Image.fromarray(mirrored)
    out.update(blank=images["blank"], repeat=images["duplicate"])
    if not np.array_equal(out["bb"], b) or not np.array_equal(out["aa"], a):
        raise ValueError("The endpoints must agree with the original exchange")
    if not all(np.array_equal(np.asarray(x)[~mask], a[~mask]) for x in out.values()):
        raise ValueError("Unexpected change to host outside the margin")
    return {key: out[key] for key in VIEWS}

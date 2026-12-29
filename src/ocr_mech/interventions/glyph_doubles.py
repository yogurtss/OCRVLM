"""Test for a missed repeated letter, outside the four best segmentation paths."""

import numpy as np

from ..metrics import glyph_evidence, print_alignment, registered_edit


def longer(word, expected, advance):
    """Only consider duplications that reduce absolute advance error."""
    old = advance(word)
    if expected <= old:
        return
    seen = set()
    for i, c in enumerate(word):
        if not ("a" <= c <= "z"):
            continue
        new = word[:i] + c + word[i:]
        if new in seen or not glyph_evidence.WORD.fullmatch(new):
            continue
        seen.add(new)
        if abs(expected - advance(new)) < expected - old:
            yield new


def additions(image, obs, accepted, bank):
    if not obs["words"]:
        return []
    occupied = {e["start"] for e in accepted}
    cfg = obs["layout"]
    pixels = np.asarray(image.convert("RGB"))
    ink = 1.0 - pixels.mean(2, dtype=np.float32) / 255
    rows = list(print_alignment.lines(ink, cfg["gutter"]))
    advance = bank.align.banks[cfg["face"]].advances
    font = bank.fonts[cfg["face"]]
    results = []
    for word in obs["words"]:
        if word["start"] in occupied:
            continue
        old = word["word"]
        l, t, r, d = word["box"]
        width = (r - l) / obs["scale"] + 0.045
        options = list(longer(old, width, advance))
        if not options:
            continue
        lines = [
            base
            for top, bottom, base, x, mask in rows
            if (t, d) == (top, bottom) and x <= l < r <= x + len(mask)
        ]
        if len(lines) != 1:
            continue
        target = 1.0 - pixels[t:d, l:r].astype(np.float32).reshape(d - t, -1) / 255

        def raster(text, baseline=lines[0] - t, shape=target.shape):
            return registered_edit.views(
                bank.render(font, text), cfg["em"], baseline, cfg["size"], shape
            )

        original = raster(old)
        possible = []
        for new in options:
            fit = glyph_evidence.compare(target, original, raster(new))
            if fit["ink"] >= 0.80 and fit["ink_gain"] > 0 and fit["edge_gain"] > 0:
                possible.append(dict(start=word["start"], old=old, new=new, box=word["box"], **fit))
        if possible:
            results.append(max(possible, key=lambda x: x["ink_gain"]))
    return results

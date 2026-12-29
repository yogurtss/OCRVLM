"""Place the gap on the opposite side of a disputed cell to hold its pixels fixed."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFont

from .faithful_words import FONT, letter_index, matched_words

VIEWS = ("outer", "inner", "half")
TARGETS = ("changed", "regular", "hidden")


def examples(rows):
    pairs = {}
    for r in rows:
        by_type = pairs.setdefault(r["meta"]["pair"], {})
        if r["kind"] in by_type:
            raise ValueError("Repeated word condition")
        by_type[r["kind"]] = r
    for key, table in pairs.items():
        if set(table) != {"changed", "regular"}:
            raise ValueError("Incomplete matched alternative")
        first, second = table["changed"], table["regular"]
        if (
            first["group_id"] != second["group_id"]
            or first["gt"] != second["alternative"]
            or second["gt"] != first["alternative"]
        ):
            raise ValueError("Mixed words or pages")
        yield key, first, second


def render(changed, regular):
    a, b, cell = matched_words(changed, regular)
    index = letter_index(changed, regular)
    cut = len(changed) // 2
    font = ImageFont.truetype(FONT, 16)
    x = 2 + sum(
        int(np.ceil(max(font.getlength(u), font.getlength(v))))
        for u, v in zip(changed[:cut], regular[:cut], strict=True)
    )
    w, h = a.size
    left = index < cut
    if (left and x < cell[2]) or (not left and x > cell[0]):
        raise ValueError("Cut intersects target")
    gap = round(0.8 * h)
    offset = 0 if left else gap
    hidden = a.copy()
    hidden.paste("white", cell)
    inputs = {}
    for target, word in zip(TARGETS, (a, b, hidden), strict=True):
        outer = Image.new("RGB", (w + gap, h), "white")
        outer.paste(word, (offset, 0))
        inner = Image.new("RGB", outer.size, "white")
        inner.paste(word.crop((0, 0, x, h)), (0, 0))
        inner.paste(word.crop((x, 0, w, h)), (x + gap, 0))
        half = inner.copy()
        half.paste("white", (x, 0, w + gap, h) if left else (0, 0, x + gap, h))
        for name, im in zip(VIEWS, (outer, inner, half), strict=True):
            inputs[target, name] = im
            if not np.array_equal(
                np.asarray(im)[:, cell[0] + offset : cell[2] + offset],
                np.asarray(word)[:, cell[0] : cell[2]],
            ):
                raise ValueError("Contested pixels moved")
        if not np.array_equal(
            np.sort(np.asarray(outer), axis=1), np.sort(np.asarray(inner), axis=1)
        ):
            raise ValueError("Ink changed")
    return inputs, dict(
        split=cut, column=x, cell=[cell[0] + offset, cell[2] + offset], left=left, gap=gap
    )


def strings(text, split, left):
    return dict(
        literal=text,
        boundary=text,
        space=text[:split] + " " + text[split:],
        half=text[:split] if left else text[split:],
    )

"""Check whether an aligned final number has ink on the last line of a list."""

import re

import numpy as np


TAIL = re.compile(r"(?P<suffix>(?:[.．·…]\s*){2,}[0-9]{1,3})[ \t]*$")


def bands(image):
    gray = np.asarray(image.convert("L"), dtype=float)
    if np.median(gray) < 128:
        gray = 255 - gray
    ink = gray < min(190, np.percentile(gray, 90)-50)
    if ink.mean() > 0.4:
        return []
    active = np.flatnonzero(ink.any(axis=1))
    if not active.size:
        return []
    rows = []
    for group in np.split(active, np.flatnonzero(np.diff(active) > 1)+1):
        if len(group) >= 6:
            last = int(np.flatnonzero(ink[group].any(axis=0))[-1])
            rows.append((last, len(group)))
    return rows


def protect(image, text):
    """Keep all text outside a disputed final leader and number, including newlines."""
    same = dict(pred=text, text_only=text, eligible=False)
    rows = [m for m in re.finditer(r"[^\r\n]+", text) if m[0].strip()]
    if len(rows) < 3:
        return same
    matches = [TAIL.search(m[0]) for m in rows[-3:]]
    if not all(matches) or any(not m.string[:m.start()].strip() for m in matches):
        return same
    a, b = matches[-1].span("suffix")
    start = rows[-1].start()
    reduced = text[:start+a] + text[start+b:]
    evidence = bands(image)
    enough = len(rows) == len(evidence)
    if enough:
        (x, h), (y, k), (z, last_height) = evidence[-3:]
        height = float(np.median([h, k, last_height]))
        enough = (min(h, k, last_height) >= height/2 and abs(x-y) <= height/2
                  and min(x, y)-z >= height)
    return dict(pred=reduced if enough else text, text_only=reduced, eligible=True)

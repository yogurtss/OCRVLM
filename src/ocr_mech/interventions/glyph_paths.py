"""Minimum-cost character segmentations and the best single edits of a transcript.

The horizontal coordinate is in samples of the *image*, never token IDs. Every glyph
owns a nonempty interval. The prefix and suffix charts are shared by every branch.
"""

from __future__ import annotations

from dataclasses import dataclass
from string import ascii_letters, ascii_lowercase

import numpy as np

ALPHABET = ascii_lowercase + ascii_letters[26:] + ".,;:!?'()-"
LETTERS = len(ascii_lowercase)
SYMBOLS = {c: i for i, c in enumerate(ALPHABET)}


@dataclass(frozen=True)
class Path:
    word: str
    cost: float
    index: int
    action: str


def charts(cost, ids):
    """cost[c, x, k] assigns columns [x, x+k+1) to character c."""
    if cost.ndim != 3 or not all(cost.shape) or any(not 0 <= i < len(cost) for i in ids):
        raise ValueError("Invalid glyph cost table or transcript")
    _, width, spans = cost.shape
    shape = (len(ids) + 1, width + 1)
    left = np.full(shape, np.inf)
    right = left.copy()
    left[0, 0] = right[-1, -1] = 0.0
    step = np.arange(1, spans + 1)
    starts = np.arange(width)[:, None]
    ends = starts + step
    # Out-of-range states map to an extra +infinity boundary.
    forward = np.minimum(ends, width + 1)
    backward = np.maximum(starts + 1 - step, -1)
    for i, c in enumerate(ids):
        prev = left[i, backward]
        prev[backward < 0] = np.inf
        left[i + 1, 1:] = (prev + cost[c, backward, step - 1]).min(1)
    for i in reversed(range(len(ids))):
        tail = np.append(right[i + 1], np.inf)[forward]
        right[i, :-1] = (cost[ids[i]] + tail).min(1)
    return left, right, forward


def alternatives(cost, word, limit=4):
    """Search substitutions, insertions and deletions, deduplicating repeated letters."""
    if not word or len(cost) != len(ALPHABET) or any(c not in SYMBOLS for c in word):
        raise ValueError("Unsupported word or alphabet")
    ids = [SYMBOLS[c] for c in word]
    f, b, ends = charts(cost, ids)
    rivals = {}

    def propose(index, stop, new, value, action):
        seq = word[:index] + new + word[stop:]
        if not seq or seq == word or not np.isfinite(value):
            return
        if seq not in rivals or rivals[seq].cost > value:
            rivals[seq] = Path(seq, float(value), index, action)

    letters = cost[:LETTERS]
    # For each slot retain the best costs of all possible replacement letters.
    # Evaluate only starts reachable both from the left and from the right.
    for i in range(len(word) + 1):
        if i < len(word) and word[i] in ascii_lowercase:
            value = (f[i] + b[i + 1]).min()
            propose(i, i + 1, "", value, "delete")
        for step, action in ((1, "replace"), (0, "insert")):
            if step and (i == len(word) or word[i] not in ascii_lowercase):
                continue
            if not step and not (
                (i < len(word) and word[i].isalpha()) or (i > 0 and word[i - 1].isalpha())
            ):
                continue
            outside = f[i, :-1, None] + np.append(b[i + step], np.inf)[ends]
            x, k = np.where(np.isfinite(outside))
            if not len(x):
                continue
            values = (letters[:, x, k] + outside[x, k]).min(1)
            for j in np.argsort(values, kind="stable")[: limit + 1]:
                propose(i, i + step, ALPHABET[j], values[j], action)
    original = Path(word, float(f[-1, -1]), -1, "keep")
    best = sorted(rivals.values(), key=lambda x: (x.cost, x.word))
    return original, best[:limit]

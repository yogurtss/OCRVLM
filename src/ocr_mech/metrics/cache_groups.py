"""Measure the effect of crossing a segmentation key with a spelling value at one cache group."""

from itertools import product
from math import isfinite
import random
from statistics import fmean

from . import token_reuse


COUNT = 32
SHAPE = (512, 144)
FRAME = {"before": "The first entry was ", "bridge": ". The next entry was ", "tail": "."}
# Base spelling, key from the same tokenization, and value spelling.
DESIGN = tuple(product((0, 1), repeat=3))


def calibration(tokenizer, seed):
    """Without any development or evaluation texts, generate counterfactual pairs deterministically."""
    rng = random.Random(seed)
    vowels = "aeiou"
    consonants = "bcdfghjklmnprstvwz"
    seen = set()
    rows = []
    for _ in range(256):
        size = rng.randrange(6, 11)
        pools = [(consonants, vowels)[j % 2] for j in range(size)]
        letters = [rng.choice(p) for p in pools]
        j = rng.randrange(2, size-1)
        first = "".join(letters)
        letters[j] = rng.choice(pools[j].replace(letters[j], ""))
        second = "".join(letters)
        if seen.intersection((first, second)):
            continue
        words = dict(O=first, X=second)
        if rng.randrange(2):
            words = dict(O=second, X=first)
        plan = token_reuse.design(tokenizer, FRAME, words, "cue")
        if plan["status"] == "ok":
            rows.append(dict(words=words, plan=plan))
            seen.update(words.values())
        if len(rows) == COUNT:
            return rows
    raise ValueError("Insufficient decodable pairs")


def donors(q):
    if q not in (0, 1):
        raise ValueError("Unknown query")
    return [(2*(q if match else 1-q)+base, 2*q+spelling, 2*q+base)
            for base, match, spelling in DESIGN]


def interaction(tables):
    """Average over query and base spelling. Subtract mismatching from matching effect."""
    if len(tables) != 2 or any(len(row) != len(DESIGN) for row in tables):
        raise ValueError("Incomplete crossing")
    if not all(isfinite(x) for row in tables for x in row):
        raise ValueError("Non-finite score")
    diffs = [v[j+3]-v[j+2]-v[j+1]+v[j] for v in tables for j in (0, 4)]
    return fmean(diffs)


def name(address):
    layer, index = address
    if min(layer, index) < 0:
        raise ValueError("Negative cache group address")
    return f"{layer:03d}.{index:03d}"


def ranking(records):
    """Select by mean interaction on the blank input only. Resolve exact ties in address order."""
    if len(records) != COUNT:
        raise ValueError("Incomplete discovery set")
    names = sorted(records[0]["effects"])
    if not names or any(sorted(v["effects"]) != names for v in records):
        raise ValueError("Inconsistent group census")
    ranked = []
    for key in names:
        values = [interaction(r["effects"][key]) for r in records]
        ranked.append(dict(group=key, mean=fmean(values), positive=sum(v > 0 for v in values),
                           negative=sum(v < 0 for v in values), n=len(values)))
    return sorted(ranked, key=lambda x: (-x["mean"], x["group"]))

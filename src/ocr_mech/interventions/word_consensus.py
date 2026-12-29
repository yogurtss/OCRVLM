"""Make substitutions only at uniquely localized words, preserving the surrounding strip."""

from __future__ import annotations

from collections import Counter, defaultdict
import re
import string

from .printed_words import WORDS
from .word_views import one_edit

READINGS = ("line", "raw", "rgb", "bgr", "gap", "spaced")
EVIDENCE = ("line", "raw", "rgb", "gap", "spaced")
FILTERS = ("mode", "agreement", "replicated", "four", "all")
METHODS = READINGS + FILTERS


def cleaned(record):
    """Ignore incidental boundary punctuation only when proposing alphabetic replacements."""
    return {key: record[key].strip(string.punctuation) for key in READINGS}


def choices(word):
    """Return unconditional controls, independent-view agreement, and refusals."""
    readings = cleaned(word)
    votes = Counter(readings[k] for k in EVIDENCE)
    top = votes.most_common()
    modal = top[0][0] if len(top) == 1 or top[0][1] > top[1][1] else ""
    line = readings["line"]
    ordinary = {readings["raw"], readings["rgb"]}
    separated = {readings["gap"], readings["spaced"]}
    count = votes[modal]
    return dict(
        **readings,
        mode=modal,
        agreement=line if line in ordinary else "",
        replicated=modal if modal in ordinary and modal in separated and count >= 3 else "",
        four=modal if count >= 4 else "",
        all=modal if count == 5 else "",
    )


def _flank(text):
    return re.sub("[^a-z0-9]", "", text.lower())[:12]


def _common(first, second):
    for i, (a, b) in enumerate(zip(first, second)):
        if a != b:
            return i
    return min(len(first), len(second))


def context(text, start, end):
    return _flank(text[:start][::-1]), _flank(text[end:])


def index(text):
    entries = defaultdict(list)
    for m in WORDS.finditer(text):
        entries[len(m[0])].append((m, context(text, *m.span())))
    return entries


def locate(neighbors, candidates, reading):
    """Maximize exact left and right support. Ties and weak matches abstain."""
    entries = []
    for m, ctx in candidates[len(reading)]:
        if m[0] != reading and one_edit(m[0], reading) is None:
            continue
        left, right = (_common(x, y) for x, y in zip(ctx, neighbors, strict=True))
        entries.append((left + right, m))
    entries.sort(key=lambda x: -x[0])
    if not entries or (len(entries) > 1 and entries[0][0] == entries[1][0]):
        return None
    score, target = entries[0]
    if score < 3 and not (len(reading) >= 8 and len(entries) == 1):
        return None
    return target


def proposals(text, regions):
    """Each accepted location has one source crop, one target word and one disputed letter."""
    matches = index(text)
    readings = " ".join(line["text"] for line in regions)
    pos = 0
    claims = {k: defaultdict(list) for k in METHODS}
    for line in regions:
        for word in line["words"]:
            a, b = word["span"]
            if line["text"][a:b] != word["line"]:
                raise ValueError("Stale text coordinates")
            ctx = context(readings, pos + a, pos + b)
            for name, src in choices(word).items():
                if not (src.isalpha() and src.isascii() and len(src) >= 4):
                    continue
                m = locate(ctx, matches, src)
                if m is None:
                    continue
                claims[name][m.start()].append(
                    dict(start=m.start(), end=m.end(), old=m[0], new=src, box=word["box"])
                )
        pos += len(line["text"]) + 1
    return {
        k: [v[0] for v in loc.values() if len(v) == 1 and v[0]["new"] != v[0]["old"]]
        for k, loc in claims.items()
    }


def revise(text, edits):
    parts = []
    end = 0
    for edit in sorted(edits, key=lambda e: e["start"]):
        start, stop, old, new = (edit[k] for k in ("start", "end", "old", "new"))
        if start < end or text[start:stop] != old or one_edit(old, new) is None:
            raise ValueError("Overlapping, stale or nonlocal substitution")
        parts.extend([text[end:start], new])
        end = stop
    return "".join([*parts, text[end:]])


def complete(regions, method=None):
    """The independent reader's strip, with optional word votes and no VLM support."""
    out = []
    for line in regions:
        text = line["text"]
        edits = []
        if method is not None:
            for word in line["words"]:
                new = choices(word)[method]
                old = word["line"]
                if one_edit(old, new) is not None:
                    edits.append(dict(start=word["span"][0], end=word["span"][1], old=old, new=new))
        out.append(revise(text, edits))
    return "\n".join(out)

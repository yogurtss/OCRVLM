"""Align complementary, incomplete OCR readings to one raw paragraph without a reference."""

from collections import defaultdict
import re

from ..interventions.word_consensus import revise
from ..interventions.word_views import one_edit


TOKENS = re.compile(r"[A-Za-z0-9]+")
SPLITS = ("contiguous", "alternate", "thirds")
METHODS = (*SPLITS, "confirmed")


def similarity(old, new):
    """Two points for an exact anchor, one for a same-case one-letter substitution."""
    if old == new:
        return 2
    if len(old) < 4 or not old.isalpha() or not new.isalpha():
        return 0
    i = one_edit(old, new)
    return int(i is not None and old[i].islower() == new[i].islower())


def optimum(weights, columns):
    """Maximum score over all ordered matchings. Unread words are allowed on either side."""
    result = [[0] * (columns + 1)]
    for row in weights:
        if len(row) != columns:
            raise ValueError("Inconsistent alignment table")
        prev, now = result[-1], [0]
        for j, w in enumerate(row):
            now.append(max(prev[j+1], now[j], prev[j] + w))
        result.append(now)
    return result


def possibilities(original, part):
    """List every possible partner and whether this token can be skipped at optimum."""
    old, new = list(TOKENS.finditer(original)), list(TOKENS.finditer(part))
    n, m = len(old), len(new)
    weights = [[similarity(a[0], b[0]) for b in new] for a in old]
    forward = optimum(weights, m)
    reverse = optimum([row[::-1] for row in weights[::-1]], m)
    score = forward[n][m]
    for i, u in enumerate(old):
        choices = [j for j, w in enumerate(weights[i])
                   if w and forward[i][j] + w + reverse[n-i-1][m-j-1] == score]
        optional = any(forward[i][j] + reverse[n-i-1][m-j] == score for j in range(m+1))
        yield u, choices, optional, new


def candidates(original, parts):
    """Demand a forced match in one part. A possible match in another part vetoes a change."""
    offers = defaultdict(list)
    for part in parts:
        for word, ids, optional, terms in possibilities(original, part):
            if not ids or len(word[0]) < 4:
                continue
            new = terms[ids[0]][0] if not optional and len(ids) == 1 else None
            offers[word.start(), word.end(), word[0]].append(new)
    out = []
    for (start, end, old), readings in sorted(offers.items()):
        if len(readings) != 1 or readings[0] is None:
            continue
        new = readings[0]
        i = one_edit(old, new)
        if i is not None and 0 < i < len(old)-1:
            out.append(dict(start=start, end=end, old=old, new=new))
    return out


def reconcile(original, views, tokenizer, limit, method):
    """Abstain on any incomplete part, ambiguity, conflict or failed round trip."""
    if method not in METHODS:
        raise ValueError("Unrecognized partition")
    required = ("alternate", "thirds") if method == "confirmed" else (method,)
    all_edits = []
    for name in required:
        if name not in views:
            return dict(pred=original, edits=[], status="inactive")
        rows = views[name]
        if len(rows) != (3 if name == "thirds" else 2):
            raise ValueError("Missing complementary reading")
        if any(r["capped"] or not r["pred"].strip() or "�" in r["pred"] for r in rows):
            return dict(pred=original, edits=[], status="invalid_part")
        all_edits.append(candidates(original, [r["pred"] for r in rows]))
    edits = [e for e in all_edits[0] if all(e in t for t in all_edits[1:])]
    if not edits:
        return dict(pred=original, edits=[], status="unchanged")
    y = revise(original, edits)
    ids = tokenizer.encode(y, add_special_tokens=False)
    if not ids or len(ids) >= limit or tokenizer.decode(ids, skip_special_tokens=True) != y:
        return dict(pred=original, edits=[], status="invalid_output")
    return dict(pred=y, edits=edits, status="edited")

"""A scoring-only check of the specified letter when the rest of a marked word is imperfect."""

from __future__ import annotations

from collections import Counter
import re

from . import spelling_neighbors as nearby


WORD = re.compile(r"[A-Za-z]+(?:-[A-Za-z]+)*")


def pattern(span):
    a, b = (span[s].rstrip(".,") for s in ("visible", "prior"))
    delta = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    if len(a) != len(b) or len(delta) != 1 or not (WORD.fullmatch(a) and WORD.fullmatch(b)):
        raise ValueError("Expected a word with exactly one letter substitution")
    j, = delta
    if "-" in (a[j], b[j]):
        raise ValueError("Expected a change at a letter")
    return a[:j], a[j], b[j], a[j+1:]


def prefix_costs(target, text):
    """Levenshtein distance from target to every prefix, including the empty one."""
    prev = list(range(len(text)+1))
    for i, a in enumerate(target, 1):
        cur = [i]
        for j, b in enumerate(text, 1):
            cur.append(min(prev[j-1]+(a != b), cur[-1]+1, prev[j]+1))
        prev = cur
    return prev


def align(left, right, token):
    """Enumerate the value of a free letter and the possibility that it was deleted."""
    before = prefix_costs(left, token)
    after = prefix_costs(right[::-1], token[::-1])[::-1]
    for i, char in enumerate(token):
        if char != "-":
            yield before[i]+after[i+1], i
    yield min(a+b for a, b in zip(before, after, strict=True))+1, None


def locate(text, span, note):
    """Choose a unique placement using only neighbors and the unchanged parts of the label."""
    pre, x, o, post = pattern(span)
    left, right, _ = nearby.neighbors(note)
    if not (left or right):
        return "unmarked", None
    size = len(pre)+1+len(post)
    cap = int(size >= 6)+int(size >= 10)
    options = []
    for tok in WORD.finditer(text):
        if abs(len(tok[0])-size) > cap:
            continue
        if left:
            preceding = nearby.LETTERS.findall(text, 0, tok.start())
            if not preceding or nearby.token_id(preceding[-1]) != left:
                continue
        if right:
            following = nearby.LETTERS.search(text, tok.end())
            if not following or nearby.token_id(following[0]) != right:
                continue
        for cost, i in align(pre, post, tok[0]):
            if cost <= cap:
                options.append((cost, None if i is None else tok.start()+i))
    if not options:
        return "unlocated", None
    best = min(r[0] for r in options)
    indices = [pos for cost, pos in options if cost == best]
    if len(indices) != 1:
        return "ambiguous", None
    j, = indices
    if j is None:
        return "deleted", best
    return {x: "visible", o: "prior"}.get(text[j], "other"), best


def summarize(rows, notes, predictions, methods):
    if not methods or len(methods) != len(set(methods)):
        raise ValueError("Missing or duplicate methods")
    keys = {r["sample_id"] for r in rows}
    if not rows or len(keys) != len(rows) or keys != notes.keys() or keys != predictions.keys():
        raise ValueError("Expected all marked words")
    labels = ("n", "same", "unmarked", "unlocated", "ambiguous", "deleted", "visible",
              "prior", "other", "visible_zero", "visible_one", "visible_two", "prior_extra",
              "control_visible", "control_prior", "control_other")
    totals = {k: Counter(dict.fromkeys(labels, 0)) for k in methods}
    for i, row in enumerate(rows):
        key = row["sample_id"]
        null = next((rows[(i+j) % len(rows)] for j in range(1, len(rows))
                     if rows[(i+j) % len(rows)]["group_id"] != row["group_id"]), None)
        if null is None:
            raise ValueError("A different source page is required")
        control = null["sample_id"]
        for span, note in zip(row["spans"], notes[key], strict=True):
            if span["visible"] == span["prior"]:
                for t in totals.values():
                    t["same"] += 1
                continue
            for m, t in totals.items():
                status, edits = locate(predictions[key][m], span, note)
                wrong, _ = locate(predictions[control][m], span, note)
                t["n"] += 1
                t[status] += 1
                if status == "visible":
                    t[("visible_zero", "visible_one", "visible_two")[edits]] += 1
                if status == "prior" and edits:
                    t["prior_extra"] += 1
                if wrong in ("visible", "prior", "other"):
                    t["control_"+wrong] += 1
    for name, t in totals.items():
        if sum(t[k] for k in labels[2:9]) != t["n"]:
            raise ValueError("Unaccounted positions")
        yield dict(method=name, **t)

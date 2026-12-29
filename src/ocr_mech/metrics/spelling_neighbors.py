"""Separate an OCR substitution at a marked position from a correct word elsewhere."""

from collections import Counter, defaultdict
from hashlib import sha256
import re

from .paired_blocks import exchange, holm
from .target_spelling import occurrences


LETTERS = re.compile("[A-Za-z]+")


def token_id(token):
    if LETTERS.fullmatch(token) is None:
        raise ValueError("A neighboring token must be a nonempty ASCII letter run")
    return sha256(token.encode("ascii")).hexdigest()


def neighbors(note):
    """Both sides can be absent. Do not count those trials as located."""
    left, right, repeats = note
    for side in (left, right):
        if side is not None and not re.fullmatch("[0-9a-f]{64}", side):
            raise ValueError("Malformed neighbor annotation")
    if repeats is not None and (type(repeats) is not int or repeats < 0):
        raise ValueError("Malformed count of other spelling occurrences")
    return left, right, repeats


def read_position(text, span, note):
    """Locate either alternative at exactly one position using all available neighbors."""
    left, right, repeats = neighbors(note)
    visible, prior = (span[k].rstrip(".,") for k in ("visible", "prior"))
    if not visible or not prior or visible == prior:
        raise ValueError("Expected distinguishable nonempty spellings")
    seen = occurrences(text, visible)
    rivals = occurrences(text, prior)
    candidates = []
    if left or right:
        for word, slots in (("visible", seen), ("prior", rivals)):
            for start, stop in slots:
                if left:
                    tokens = LETTERS.findall(text, 0, start)
                    if not tokens or token_id(tokens[-1]) != left:
                        continue
                if right:
                    token = LETTERS.search(text, stop)
                    if not token or token_id(token[0]) != right:
                        continue
                candidates.append((word, start, stop))
    word, start, stop = candidates[0] if len(candidates) == 1 else ("none", None, None)
    right_place = word == "visible"
    return dict(
        position=word, start=start, stop=stop,
        stats=dict(n=1, scorable=bool(left or right), two=bool(left and right),
                   repeated=bool(repeats), unknown=repeats is None, any_visible=bool(seen),
                   any_prior=bool(rivals), both=bool(seen and rivals), repeated_both=bool(seen and rivals and repeats),
                   ambiguous=len(candidates) > 1, target=right_place, prior=word == "prior",
                   unresolved=word == "none", located_both=right_place and bool(rivals),
                   repeated_located=bool(repeats) and right_place,
                   repeated_retained=bool(repeats) and right_place and len(rivals) == repeats,
                   count_match=right_place and repeats is not None and len(rivals) == repeats),
    )


def transition(before, after, a, b):
    """Identify exact in-place reversals even when another ordinary spelling was retained."""
    x, y = a["position"], b["position"]
    changed = (x, y) == ("prior", "visible")
    site = (a["start"], a["stop"])
    exact = (changed and site == (b["start"], b["stop"]) and
             before[:a["start"]] == after[:b["start"]] and before[a["stop"]:] == after[b["stop"]:])
    return dict(wins=x != "visible" and y == "visible", losses=x == "visible" and y != "visible",
                prior_to_target=changed, target_to_prior=(x, y) == ("visible", "prior"),
                single_swap=exact)


def evaluate(rows, notes, predictions, references):
    """Score each target once. Exchange signs by page within a single reference family."""
    if not rows or not references or len(set(references)) != len(references):
        raise ValueError("Missing examples or repeated comparison")
    keys = {r["sample_id"] for r in rows}
    if len(keys) != len(rows) or not (keys == predictions.keys() == notes.keys()):
        raise ValueError("Inconsistent crop keys")
    totals, groups = defaultdict(Counter), defaultdict(Counter)
    for row in rows:
        key, page = row["sample_id"], row["group_id"]
        for span, note in zip(row["spans"], notes[key], strict=True):
            neighbors(note)
            if span["visible"] == span["prior"]:
                continue
            data = predictions[key]
            views = {k: read_position(text, span, note) for k, text in data.items()}
            for ref, method in references:
                a, b = views[ref], views[method]
                counts = transition(data[ref], data[method], a, b)
                t = totals[ref, method]
                t.update(b["stats"])
                t.update(counts)
                groups[ref, method][page] += int(counts["wins"]) - int(counts["losses"])
    results = []
    for ref, method in references:
        t, pages = totals[ref, method], groups[ref, method]
        difference = t["wins"] - t["losses"]
        if not pages or t["target"] + t["prior"] + t["unresolved"] != t["n"] or sum(pages.values()) != difference:
            raise ValueError("No comparisons or inconsistent counts")
        result = dict(reference=ref, method=method, pages=len(pages), **t,
                      base=t["target"] - difference, gain=difference,
                      min_without_page=difference - max(pages.values()))
        if ref != method:
            result["exact"] = exchange(pages.values())
        results.append(result)
    return results


def adjusted(rows, count):
    primary = [r for r in rows if "exact" in r]
    if len(primary) != count:
        raise ValueError("Incomplete comparisons")
    values = [r["exact"] for r in primary]
    adjusted_values = iter(holm(values))
    for result in rows:
        data = result.copy()
        p = data.pop("exact", None)
        if p is None:
            yield dict(**data, p_exact="", p="", p_holm="")
        else:
            yield dict(**data, p_exact=str(p), p=float(p), p_holm=float(next(adjusted_values)))

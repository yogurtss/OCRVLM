"""Position and spelling co-vary independently in four views of the same paragraph."""

from collections import Counter
import re

from .paired_blocks import exchange, holm
from .spelling_neighbors import LETTERS, token_id


MIXED = ("XO", "OX")
CASES = (*MIXED, "OO", "XX")
READERS = ("original", "spaced", "pp6_lines", "pp6_votes", "copy_agreement", "copy_votes", "checked")
ENDPOINTS = ("track", "right_OO")


def forms(span):
    result = {k: span[f].rstrip(".,") for k, f in (("X", "visible"), ("O", "prior"))}
    if (any(not LETTERS.fullmatch(value) for value in result.values()) or
            len(result["X"]) != len(result["O"]) or
            sum(x != y for x, y in zip(*result.values(), strict=True)) != 1):
        raise ValueError("Expected two words differing in one ASCII letter")
    return result


def validate(sample):
    forms(sample["span"])
    anchors = sample["anchors"]
    if (sample["original"] not in MIXED or type(sample["count"]) is not int or sample["count"] < 1 or
            len(anchors) != 2 or anchors[0] == anchors[1]):
        raise ValueError("Expected two distinct, ordered positions")
    for pair in anchors:
        if (len(pair) != 2 or not any(pair) or
                any(len(side) > 3 or any(not re.fullmatch("[a-f0-9]{64}", t) for t in side)
                    for side in pair)):
            raise ValueError("Malformed neighboring words")


def align(text, labels, anchors):
    """Do not use the expected assignment, or select the friendlier of two occurrences."""
    by_word = {word: letter for letter, word in labels.items()}
    tokens = list(LETTERS.finditer(text))
    hashed = [token_id(t[0]) for t in tokens]
    choices = [(i, by_word[t[0]]) for i, t in enumerate(tokens) if t[0] in by_word]
    seen = []
    for left, right in anchors:
        matches = [(i, letter) for i, letter in choices
                   if i >= len(left) and hashed[i-len(left):i] == left and
                   hashed[i+1:i+1+len(right)] == right]
        seen.append(matches[0] if len(matches) == 1 else (None, "?"))
    (first, a), (last, b) = seen
    outside = None
    if first is not None and last is not None:
        if first >= last:
            a = b = "?"
        else:
            left_token, right_token = tokens[first], tokens[last]
            outside = (text[:left_token.start()], text[left_token.end():right_token.start()],
                       text[right_token.end():])
    return dict(at=a+b, bag="".join(v for _, v in choices), outside=outside)


def indicators(sample, texts):
    """Report position, any mention, misses and spillover with fixed denominators."""
    validate(sample)
    if set(texts) != set(CASES) or not all(isinstance(s, str) for s in texts.values()):
        raise ValueError("Missing or extra reading")
    labels = forms(sample["span"])
    v = {k: align(t, labels, sample["anchors"]) for k, t in texts.items()}
    ok = {k: r["at"] == k for k, r in v.items()}
    natural = sample["original"]
    tracked = ok["XO"] and ok["OX"]
    both = [set(v[k]["bag"]) == {"O", "X"} for k in MIXED]
    count = sample["count"]
    clean = tracked and all(v[k]["bag"].count("X") == 1 and v[k]["bag"].count("O") == count for k in MIXED)
    row = dict(
        n=1, track=tracked, exact_counts=clean, stable_context=tracked and v["XO"]["outside"] == v["OX"]["outside"],
        all_four=all(ok.values()), natural=ok[natural], swapped=ok[natural[::-1]],
        no_assignment_change=texts["XO"] == texts["OX"],
        unlocated=sum("?" in v[k]["at"] for k in MIXED),
        two_words=sum(both), any_altered=sum("X" in v[k]["bag"] for k in MIXED),
        altered_correct=sum(v[k]["at"][k.index("X")] == "X" for k in MIXED),
        ordinary_correct=sum(v[k]["at"][k.index("O")] == "O" for k in MIXED),
        rewrote=sum(v[k]["at"][k.index("X")] == "O" for k in MIXED),
        invented=sum(v[k]["at"][k.index("O")] == "X" for k in MIXED),
        replaced_both=sum(v[k]["at"] == "OO" for k in MIXED),
        reversed=sum(v[k]["at"] == k[::-1] for k in MIXED),
        order_only=count == 1 and all(v[k]["bag"] == k for k in MIXED),
        both_mentions=all(both), any_extra_OO="X" in v["OO"]["bag"],
        normalized_XX="O" in v["XX"]["at"],
    )
    row.update({f"right_{k}": ok[k] for k in CASES})
    # Compare the same word pixels while only the other field changes from O to X.
    for i, direction in enumerate(("later_on_first", "first_on_later")):
        for fixed in ("X", "O"):
            prefix = f"{direction}_{fixed}"
            a, b = (v[fixed+other if i == 0 else other+fixed]["at"][i] for other in ("O", "X"))
            row.update({prefix+"_gain": a != fixed and b == fixed,
                        prefix+"_loss": a == fixed and b != fixed,
                        prefix+"_O_to_X": (a, b) == ("O", "X"),
                        prefix+"_X_to_O": (a, b) == ("X", "O")})
    return Counter({k: int(c) for k, c in row.items()})


def summarize(model, samples, data):
    if not samples or {s["key"] for s in samples} != data.keys() or len({s["page"] for s in samples}) != len(samples):
        raise ValueError("Missing samples or repeated pages")
    panels = {}
    for sample in samples:
        key = sample["key"]
        trial = data[key]
        if set(trial) != set(CASES) or any(set(row) != set(READERS) for row in trial.values()):
            raise ValueError("Unpaired comparisons")
        panels[key] = {m: indicators(sample, {k: t[m] for k, t in trial.items()}) for m in READERS}
    counts, tests = [], []
    for name, select in (
        ("all", lambda s: True), ("no_third", lambda s: s["count"] == 1),
        ("no_crossing", lambda s: s["peak"] == 0),
        ("mini", lambda s: s["source"] in {"lock", "dev"}),
        ("other", lambda s: s["source"] not in {"lock", "dev"}),
    ):
        for arm in READERS:
            total = Counter()
            for s in samples:
                if select(s):
                    total.update(panels[s["key"]][arm])
            if total:
                counts.append(dict(model=model, subset=name, reader=arm, **total))
    for ref in READERS[:-1]:
        for metric in ENDPOINTS:
            paired = [r["checked"][metric] - r[ref][metric] for r in panels.values()]
            tests.append(dict(model=model, reference=ref, metric=metric, n=len(samples),
                              wins=paired.count(1), losses=paired.count(-1), net=sum(paired),
                              p_raw=float(exchange(paired))))
    return counts, tests


def adjust(tests, models):
    want = {(m, ref, k) for ref in READERS[:-1] for m in models for k in ENDPOINTS}
    if len(want) != len(tests) or {(v["model"], v["reference"], v["metric"]) for v in tests} != want:
        raise ValueError("Incomplete contrast family")
    return [dict(t, p_holm=p) for t, p in zip(tests, holm([t["p_raw"] for t in tests]), strict=True)]

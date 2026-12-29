"""Separate decoded history content from token boundaries at the earlier mention."""

from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
from math import isclose
import re
from statistics import fmean

from .paired_blocks import holm
from .spelling_history import paired


CASES = ("OO", "OX", "XO", "XX")
NAMES = ("O", "M", "X", "R")
PRIMARY = ("word_identity", "word_recode", "word_local", "first_identity", "first_recode",
           "generate_identity_X", "generate_recode_X", "generate_patch_X", "generate_patch_O")


def decode(tok, ids):
    return tok.decode(ids, skip_special_tokens=True)


def single(tok, text):
    code = tok.encode(text, add_special_tokens=False)
    if len(code) == 1 and decode(tok, code) == text and code[0] not in tok.all_special_ids:
        return code[0]
    return None


def parts(tok, text, n):
    """Look for an exact n-way split without changing any decoded characters."""
    @lru_cache(maxsize=None)
    def search(start, left):
        if left == 1:
            index = single(tok, text[start:])
            return None if index is None else [index]
        for stop in range(start+1, len(text)-left+2):
            item = single(tok, text[start:stop])
            if item is not None:
                tail = search(stop, left-1)
                if tail:
                    return [item, *tail]
        return None

    if n < 1:
        raise ValueError("Need a positive number of tokens")
    return search(0, n)


def substitute(tok, record, slot, replacement, text):
    updates = {}
    for key in ("free", "common"):
        old = record[key]
        code = old[:slot]+replacement+old[slot+1:]
        if (not 0 <= slot < len(old)-1 or old[slot] != record["free"][slot]
                or old[-1] != code[-1]):
            raise ValueError("Proposed edit crosses the decision query")
        updates[key] = code
    if (len(updates["free"]) >= 512 or decode(tok, updates["free"]) != text or
            updates["common"][:len(updates["free"])] != updates["free"]):
        raise ValueError("Different continuation or text")
    return dict(record, left=text, **updates)


def remote(tok, ordinary, length, extra):
    """Split just one later token, inside the bridge and outside the query."""
    if extra <= 0:
        return None
    seq = ordinary["free"]
    for i in sorted(range(len(seq)-1), key=lambda j: (abs(j*2-len(seq)), j)):
        start = len(decode(tok, seq[:i]))
        surface = decode(tok, [seq[i]])
        if start < length or not re.fullmatch(r" ?[A-Za-z]+", surface):
            continue
        if not ordinary["left"].startswith(surface, start):
            continue
        pieces = parts(tok, surface, extra+1)
        if pieces and decode(tok, pieces) == surface:
            return dict(record=substitute(tok, ordinary, i, pieces, ordinary["left"]), slot=i)
    return None


def match(tok, ordinary, altered, before, words):
    """Impose X's exact segmentation on O by changing one ID and preserving every other ID."""
    a, b = words["O"], words["X"]
    index, = [i for i, (u, v) in enumerate(zip(a, b, strict=True)) if u != v]
    left, right = ordinary["left"], altered["left"]
    start = len(before)
    pivot = start+index
    if (left[:start+len(a)] != before+a or right[:start+len(b)] != before+b or
            left[start+len(a):] != right[start+len(b):]):
        raise ValueError("Prefixes differ outside the first spelling")
    for record in (ordinary, altered):
        seq = record["free"]
        if decode(tok, seq) != record["left"] or not seq:
            raise ValueError("Could not recover exact prefix")
        if record["common"][:len(seq)] != seq:
            return dict(status="prefix")
    if (ordinary["suffix"] != altered["suffix"] or
            ordinary["common"][len(ordinary["free"]):] != altered["common"][len(altered["free"]):]):
        return dict(status="next_word")
    seq = altered["free"]
    slot = next(i for i in range(len(seq)) if len(decode(tok, seq[:i+1])) > pivot)
    x = decode(tok, [seq[slot]])
    j = pivot-len(decode(tok, seq[:slot]))
    if not 0 <= j < len(x) or x[j] != b[index] or slot >= len(seq)-1:
        return dict(status="unaligned")
    y = x[:j]+a[index]+x[j+1:]
    replacement = single(tok, y)
    if replacement is None:
        return dict(status="no_id")
    aligned = substitute(tok, altered, slot, [replacement], left)
    if (aligned["free"] == seq or len(aligned["free"]) != len(seq) or
            aligned["suffix"] != ordinary["suffix"]):
        raise ValueError("Unmatched ID pair")
    extra = len(seq)-len(ordinary["free"])
    other = remote(tok, ordinary, start+len(a), extra)
    histories = dict(O=ordinary, X=altered, M=aligned)
    if other:
        histories["R"] = other["record"]
    return dict(status="ok", slot=slot, offset=j, extra=extra, changed=ordinary["free"] != aligned["free"],
                remote=other["slot"] if other else None, cases=histories)


def page(series):
    """Average all four assignments of the two printed spellings within a page."""
    if set(series) != set(CASES) or len({tuple(r["grid"]) for r in series.values()}) != 1:
        raise ValueError("Missing or unaligned images")
    modes = set(series["OO"]["scores"])
    if modes not in (set(NAMES), set(NAMES[:-1])):
        raise ValueError("Missing encoding")
    if any(set(r["scores"]) != modes or set(r["words"]) != modes | {"to_X", "to_M"}
           for r in series.values()):
        raise ValueError("Inconsistent histories")
    out = {}
    for key in ("first", "word"):
        def value(k, h):
            return series[k]["scores"][h][key]

        def delta(u, v):
            return fmean(value(k, u)-value(k, v) for k in CASES)

        natural, identity, recode = delta("X", "O"), delta("X", "M"), delta("M", "O")
        if not isclose(natural, identity+recode, abs_tol=1e-8):
            raise ValueError("Recoding contrasts do not add up")
        out[key+"_natural"] = natural
        out[key+"_identity"] = identity
        out[key+"_recode"] = recode
        if "R" in modes:
            out[key+"_remote"] = delta("R", "O")
            out[key+"_local"] = delta("M", "R")
        for h in modes:
            out[key+"_print_"+h] = fmean(value(a+"X", h)-value(a+"O", h) for a in "OX")
    for shown in "OX":
        def delta(u, v):
            return fmean(int(series[a+shown]["words"][u] == "X")-int(series[a+shown]["words"][v] == "X")
                         for a in "OX")

        changes = dict(natural=delta("X", "O"), identity=delta("X", "M"), recode=delta("M", "O"),
                       forward=delta("to_X", "M"), reverse=delta("X", "to_M"),
                       patch=(delta("to_X", "M")+delta("X", "to_M"))/2)
        if "R" in modes:
            changes.update(remote=delta("R", "O"), local=delta("M", "R"))
        out.update({"generate_"+k+"_"+shown: v for k, v in changes.items()})
    return out


def summarize(records, model, cohort, seed):
    if cohort not in ("blocks", "type"):
        raise ValueError("Unknown set")
    views, units = (1, 30) if cohort == "blocks" else (2, 24)
    values, counts = defaultdict(list), defaultdict(Counter)
    status, present = Counter(), Counter()
    errors = []
    for group, plan, results in records:
        status[plan["status"]] += 1
        if plan["status"] != "ok":
            if results:
                raise ValueError("Unexpected output for an unsupported recoding")
            continue
        stats = page(results)
        present[group] += 1
        for subset, include in (("matched", True), ("changed", plan["changed"]),
                                ("longer", plan["extra"] > 0), ("remote", plan["remote"] is not None)):
            if not include:
                continue
            for k, num in stats.items():
                values[subset, k, group].append(num)
            for k, record in results.items():
                for h, v in record["words"].items():
                    counts[subset, k, h][v] += 1
        for record in results.values():
            errors.extend(t["causal_drift"] for t in record["scores"].values())
    if len(records) != views*units or not present or set(present.values()) != {views}:
        raise ValueError("Missing typeface or record")
    groups = defaultdict(list)
    for (subset, key, _), x in sorted(values.items()):
        if len(x) != views:
            raise ValueError("Different group size")
        groups[subset, key].append(fmean(x))
    effects = []
    for (subset, name), v in sorted(groups.items()):
        main = subset == "matched" and name in PRIMARY
        effects.append(dict(model=model, cohort=cohort, subset=subset, effect=name,
                            primary=main, **paired(v, seed)))
    rates = [dict(model=model, cohort=cohort, subset=s, printed=c, history=h,
                  n=sum(z.values()), X=z["X"], O=z["O"], other=z["?"])
             for (s, c, h), z in sorted(counts.items())]
    info = dict(model=model, cohort=cohort, total=units, matched=len(present),
                changed=sum(p.get("changed", False) for _, p, _ in records)//views,
                remote=sum(p.get("remote") is not None for _, p, _ in records)//views,
                no_id=status["no_id"]//views, other=(sum(status.values())-status["ok"]-status["no_id"])//views,
                max_drift=max(errors))
    return effects, rates, info


def adjusted(rows, models):
    tests = [r for r in rows if r["primary"]]
    expected = {(c, m, e) for c in ("blocks", "type") for m in models for e in PRIMARY}
    if len(tests) != len(expected) or {(r["cohort"], r["model"], r["effect"]) for r in tests} != expected:
        raise ValueError("Incomplete history tests")
    for row, value in zip(tests, holm([r["sign_p"] for r in tests]), strict=True):
        row["p_holm"] = value
    return rows

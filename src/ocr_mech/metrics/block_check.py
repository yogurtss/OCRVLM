"""Matched page scores and exact target-word occurrence under in-block checking."""

from collections import Counter, defaultdict

from ..interventions.block_check import METHOD, PANELS
from .evidence import measure


def summarize(rows, results, scorer):
    ids = {r["sample_id"] for r in rows}
    if not ids or len(rows) != len(ids) or ids != results.keys():
        raise ValueError("Expected one complete observation per input")
    counts = Counter(dict(suggestions=0, checked=0, tiny=0, rejected_budget=0))
    counts.update({"selected_" + k: 0 for k in ("original", "rows", "parts", "edge", "grid", "gap")})
    for name in PANELS:
        counts.update({name + "_" + k: 0 for k in ("matches", "original", "other", "accepted")})
    pool = defaultdict(dict)
    for key in sorted(ids):
        outputs, route, printed, checks = results[key]
        if "selected_" + route not in counts:
            raise ValueError("Unknown block decision")
        counts["selected_" + route] += 1
        counts["suggestions"] += len(printed["edits"])
        for name in PANELS:
            counts[name + "_accepted"] += checks["variants"][name]["accepted"]
        counts["rejected_budget"] += checks["variants"]["gap"]["rejected_budget"]
        for e, r in zip(printed["edits"], checks["records"], strict=True):
            if "skipped" in r:
                counts["tiny"] += 1
                continue
            counts["checked"] += 1
            for name in PANELS:
                vote = r["reads"][name]
                support = "matches" if vote == e["new"] else "original" if vote == e["old"] else "other"
                counts[name + "_" + support] += 1
        for method, text in outputs.items():
            pool[method][key] = dict(pred=text)
    contrasts = [("baseline", k, True) for k in pool]
    contrasts.extend((m, METHOD, True) for m in (
        "review", "document_extent", "block_no_gap", "block_no_spelling", "block_major"
    ))
    contrasts.extend((m, "spelling_gap", True) for m in (
        "printed_agreement", "spelling_raw", "spelling_padded", "spelling_left", "spelling_right"
    ))
    for score in measure(rows, pool, scorer, contrasts):
        yield dict(**counts, **score)

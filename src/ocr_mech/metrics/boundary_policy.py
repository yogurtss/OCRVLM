"""Compare boundary policies on the same paired natural center lines."""

from __future__ import annotations

from collections import defaultdict

from ..interventions.line_scope import letters
from ..tracing.boundary_policy import TRAJECTORIES, TRIM
from .behavior import distance
from .dataset_scores import line_counts, paired_ci
from .line_overlap import order, tokens
from .match_specificity import claims


METHODS = tuple(n for n in TRAJECTORIES if n != "repeat") + (*TRIM.values(), "first_line")


def check(readings):
    if set(readings) != set(METHODS) - {"first_line"}:
        raise ValueError("Incomplete set of policies")
    for original, clipped in TRIM.items():
        raw, short = readings[original], readings[clipped]
        if raw["ids"][: len(short["ids"])] != short["ids"]:
            raise ValueError("Early stopping changed nonterminal IDs")
        if short["truncated"] and short != raw:
            raise ValueError("Cannot be censored and stopped early")


def one(row, reads, neighbors, labels):
    check(reads)
    target = row["gt"]
    if not target or labels[row["meta"]["row_index"]] != target:
        raise ValueError("Wrong source label")
    if set(neighbors) != {"above", "below"}:
        raise ValueError("Need both neighboring rows")
    above, below = (labels[neighbors[k]["donor"]] for k in ("above", "below"))
    unique = set(tokens(target)) - set(tokens(above)) - set(tokens(below))
    raw = reads["original"]
    first = next((s for s in raw["pred"].splitlines() if s.strip()), raw["pred"])
    trimmed = dict(pred=first, truncated=raw["truncated"] and first == raw["pred"], ids=None)
    for name, item in dict(**reads, first_line=trimmed).items():
        pred = item["pred"]
        n, size, edits, insertions, _, _ = line_counts(target, pred)
        values = dict(
            chars=n, predicted=size, edits=edits, insertions=insertions,
            content_edits=distance(letters(target), letters(pred)), exact=int(target == pred),
            target=int(bool(unique & set(tokens(pred)))), truncated=int(item["truncated"]),
            changed=int(raw["pred"] != pred), same_text=int(reads["isolated"]["pred"] == pred),
        )
        if item["ids"] is not None:
            values.update(
                same_ids=int(reads["isolated"]["ids"] == item["ids"]),
                cut=int(name in TRIM.values() and len(item["ids"]) < len(
                    reads[next(k for k, v in TRIM.items() if v == name)]["ids"]
                )),
            )
        for side, (a, occluded) in (("above", (above, below)), ("below", (below, above))):
            control = labels[neighbors[side]["control"]]
            matched = order(pred, target, a, control, side)
            stricter = dict(claims(pred, target, a, control, [occluded]))
            values[side] = int(matched["donor"])
            values["strict_" + side] = stricter["strict", 4][0]
        yield name, values


def summarize(rows, traces, neighbors, labels):
    ids = [r["sample_id"] for r in rows]
    if not ids or len(ids) != len(set(ids)) or set(ids) != traces.keys():
        raise ValueError("Unpaired rows")
    groups = [r["group_id"] for r in rows]
    counts = defaultdict(list)
    for row in rows:
        trace = traces[row["sample_id"]]
        links = neighbors[row["meta"]["row_index"]]
        for method, scores in one(row, trace["readings"], links, labels):
            counts[method].append(scores)
    checks = dict(
        n=len(rows), groups=len(set(groups)),
        identity=max(t["identity"] for t in traces.values()),
        duplicate=max(t["duplicate"] for t in traces.values()),
        mismatches=sum(not t["repeated"] for t in traces.values()),
    )

    def units(stats):
        return [(g, r["chars"] - r["edits"], r["chars"]) for g, r in zip(groups, stats, strict=True)]

    contrasts = [("original", m) for m in METHODS]
    contrasts += [("isolated", m) for m in METHODS if m not in {"isolated", "original"}]
    contrasts += [("bottom_top", "top_bottom"), ("first", "first_stop"),
                  ("stop", "first_stop"), ("first_stop", "three_stop")]
    for ref, name in contrasts:
        base, new = counts[ref], counts[name]
        sums = {k: sum(r[k] for r in new) for k in new[0]}
        gaps = [a["edits"] - b["edits"] for a, b in zip(base, new, strict=True)]
        gains = [b["exact"] - a["exact"] for a, b in zip(base, new, strict=True)]
        lo, hi = paired_ci(units(base), units(new))
        yield dict(
            method=name, reference=ref, **checks, **sums,
            wins=sum(x > 0 for x in gaps), losses=sum(x < 0 for x in gaps),
            rescued=gains.count(1), harmed=gains.count(-1),
            ar=1 - sums["edits"] / sums["chars"], delta=sum(gaps) / sums["chars"],
            ci_low=lo, ci_high=hi,
        )

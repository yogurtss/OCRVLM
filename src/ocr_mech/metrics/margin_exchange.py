"""Measure movement of donor-specific n-grams under a paired margin swap."""

from __future__ import annotations

from statistics import fmean, median

from ..interventions.line_scope import letters
from .behavior import distance
from .line_overlap import tokens
from .stop_probe import _estimate


def hits(reads, target, own, alien, excluded, side):
    """Only count a four-character sequence unique to exactly one candidate source."""
    if side not in ("above", "below"):
        raise ValueError("Unknown orientation")
    sets = {k: set(tokens(t)) for k, t in dict(target=target, own=own, alien=alien).items()}
    reserved = set().union(*(set(tokens(t)) for t in excluded))
    unique = {
        k: v - reserved - set().union(*(other for j, other in sets.items() if j != k))
        for k, v in sets.items()
    }
    row = {}
    for name, value in reads.items():
        output = tokens(value["pred"])
        where = {k: [i for i, t in enumerate(output) if t in allowed] for k, allowed in unique.items()}
        info = dict(
            **{k: int(bool(p)) for k, p in where.items()},
            truncated=int(value["truncated"]),
            edits=distance(letters(value["pred"]), letters(target)),
        )
        for key in ("own", "alien"):
            comparable = bool(where[key] and where["target"])
            info[key + "_both"] = int(comparable)
            info[key + "_ordered"] = int(
                comparable and (median(where[key]) - median(where["target"]))
                * (1 if side == "below" else -1) > 0
            )
        row[name] = info
    a, b = row["original"], row["swapped"]
    return dict(
        items=row,
        identifiable=int(all(unique.values())),
        duplicate=int(reads["original"]["ids"] != reads["duplicate"]["ids"]),
        effects=dict(
            identity=(a["own"] - a["alien"] - b["own"] + b["alien"]) / 2,
            new_vs_original=b["alien"] - a["alien"],
            new_vs_reflected=b["alien"] - row["swapped_reflected"]["alien"],
            own_vs_reflected=a["own"] - row["reflected"]["own"],
            own_vs_blank=a["own"] - row["blank"]["own"],
            target_after_swap=b["target"] - a["target"],
            filter_own=a["own"] - row["original_filtered"]["own"],
            filter_alien=b["alien"] - row["swapped_filtered"]["alien"],
            filter_target=row["swapped_filtered"]["target"] - b["target"],
            switched=int(a["own"] and not a["alien"] and b["alien"] and not b["own"]),
        ),
    )


def summarize(pairs):
    if not pairs or any(len(p) != 2 for p in pairs):
        raise ValueError("Each pair must be exchanged in both directions")
    flat = [v for pair in pairs for v in pair]
    head = dict(
        pairs=len(pairs), n=len(flat), identified=sum(v["identifiable"] for v in flat),
        duplicate=sum(v["duplicate"] for v in flat),
        support=fmean(v["support"] for v in flat), area=fmean(v["area"] for v in flat),
        original_masked=sum(v["original_masked"] for v in flat),
        swapped_masked=sum(v["swapped_masked"] for v in flat),
    )

    def estimate(name, metric, fn):
        per_pair = [fmean(map(fn, pair)) for pair in pairs]
        return dict(
            **head, condition=name, metric=metric, total=sum(map(fn, flat)), **_estimate(per_pair)
        )

    for name in flat[0]["items"]:
        for metric in flat[0]["items"][name]:
            yield estimate(name, metric, lambda r: r["items"][name][metric])
    for metric in flat[0]["effects"]:
        yield estimate("contrast", metric, lambda r: r["effects"][metric])

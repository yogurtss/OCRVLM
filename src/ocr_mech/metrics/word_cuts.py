"""Estimate within-pair effects of matching text segmentation to a visual break."""

from __future__ import annotations

from statistics import fmean

from .dataset_scores import paired_ci
from ..interventions.word_views import compact


def scores(entry, view):
    """Keep absolute likelihood, discriminability and preference as separate quantities."""
    regular, changed = entry["totals"]
    a, b = view, view + 3
    first = entry["first"]
    x, y = changed[a] - regular[a], changed[b] - regular[b]
    return dict(
        true_logp=(regular[a] + changed[b]) / 2,
        false_logp=(changed[a] + regular[b]) / 2,
        response=y - x,
        bias=(x + y) / 2,
        first=first[b] - first[a],
        both=int(x < 0 < y),
    )


def alignment(measures, name, field):
    """Average of the two diagonal entries minus average of the two off the diagonal."""
    match = [measures[f"{name}{j}", j][field] for j in (0, 1)]
    mismatch = [measures[f"{name}{1 - j}", j][field] for j in (0, 1)]
    return fmean(match), fmean(mismatch)


def summarize(outputs, words, cuts):
    readings = outputs["free"]
    if len(readings) != 6:
        raise ValueError("Expected two sets of free transcriptions")
    candidates = outputs["scores"]
    measures = {(name, j): scores(s, j) for name, s in candidates.items() for j in range(3)}
    result = {}
    for name in ("cut", "space"):
        for key in measures["literal", 0]:
            matched, other = alignment(measures, name, key)
            result[name, "match", key] = matched
            result[name, "mismatch", key] = other
            result[name, "difference", key] = matched - other
    for j, position in enumerate(("near", "distant", "outer")):
        for key, value in measures["literal", j].items():
            result["literal", position, key] = value
        preds = [readings[j + i * 3]["pred"] for i in range(2)]
        pieces = [s.split() for s in preds]
        success = [int(compact(s) == w) for s, w in zip(preds, words, strict=True)]
        free = dict(
            both=min(success),
            regular=success[0],
            changed=success[1],
            spaces=fmean(len(p) > 1 for p in pieces),
            limit=fmean(readings[j + i * 3]["truncated"] for i in range(2)),
        )
        if position != "outer":
            free.update(
                split=fmean(len(p) == 2 and len(p[0]) == cuts[j] for p in pieces),
                other_split=fmean(len(p) == 2 and len(p[0]) == cuts[1 - j] for p in pieces),
            )
        for key, value in free.items():
            result["free", position, key] = value
    for key in ("both", "regular", "changed", "spaces", "limit"):
        result["free", "inside_minus_outside", key] = (
            fmean(result["free", k, key] for k in ("near", "distant"))
            - result["free", "outer", key]
        )
    result["free", "difference", "split"] = fmean(
        result["free", k, "split"] - result["free", k, "other_split"] for k in ("near", "distant")
    )
    return result


def groups(paths):
    changed = [p["cut0"] != p["cut1"] for p in paths]
    yield "all"
    yield f"changed_{sum(changed)}"
    if any(changed) and all(len(p["cut0"]) == len(p["cut1"]) for p in paths):
        yield "equal_lengths"
    if all(changed) and all(len(p["cut0"]) == len(p["cut1"]) for p in paths):
        yield "both_equal_lengths"


def aggregate(records):
    table = {}
    for group, item, words, cuts in records:
        result = summarize(item, words, cuts)
        common = max(r["common"] for r in item["scores"].values())
        for stratum in groups(item["paths"]):
            table.setdefault(stratum, []).append((group, result, common))
    for stratum, rows in table.items():
        for name, contrast, key in rows[0][1]:
            if stratum != "all" and (contrast != "difference" or name != "cut"):
                continue
            data = [(g, r[name, contrast, key], 1) for g, r, _ in rows]
            low, high = paired_ci([(g, 0, 1) for g, _, _ in data], data, seed=20261230)
            values = [v for _, v, _ in data]
            yield dict(
                stratum=stratum,
                path=name,
                contrast=contrast,
                measure=key,
                n=len(data),
                groups=len({g for g, _, _ in data}),
                mean=fmean(values),
                low=low,
                high=high,
                positive=sum(v > 0 for v in values),
                negative=sum(v < 0 for v in values),
                max_abs=max(map(abs, values)),
                max_shared=max(r[2] for r in rows),
            )

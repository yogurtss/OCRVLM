"""Separate response to a changed glyph from a shift favoring the conventional spelling."""

from __future__ import annotations

from statistics import fmean

from ..data.word_spacing import TARGETS, VIEWS
from ..interventions.word_views import compact
from .dataset_scores import paired_ci


def pair_metrics(case):
    changed, regular, entry = case
    values = {}
    for j, view in enumerate(VIEWS):
        if view == "half":
            x = entry["info"]["split"]
            a, b = (
                [s[:x] for s in (changed, regular)]
                if entry["info"]["left"]
                else [s[x:] for s in (changed, regular)]
            )
        else:
            a, b = changed, regular
        outputs = entry["free"][j :: len(VIEWS)]
        if len(outputs) != len(TARGETS):
            raise ValueError("Missing visual conditions")
        u, v, g = [compact(r["pred"]) for r in outputs]
        system = "greedy"
        for key, n in dict(
            both=int(u == a and v == b),
            changed=int(u == a),
            regular=int(v == b),
            to_regular=int(u == b),
            to_changed=int(v == a),
            hidden_regular=int(g == b),
            hidden_changed=int(g == a),
            spaces=int(len(outputs[0]["pred"].strip().split()) > 1),
            limit=sum(r["truncated"] for r in outputs[:2]),
        ).items():
            values[view, system, key] = n
        for name, scores in entry["scores"].items():
            if (view == "half") != (name == "half"):
                continue
            for field in ("total", "first"):
                lhs, rhs, hidden = scores[field][j :: len(VIEWS)]
                system = name + "_" + field
                for key, n in dict(
                    response=lhs - rhs,
                    midpoint=(lhs + rhs) / 2,
                    hidden=hidden,
                    both=int(lhs > 0 > rhs),
                    changed=int(lhs > 0),
                    regular=int(rhs < 0),
                    subtract=int(lhs - hidden > 0 > rhs - hidden),
                ).items():
                    values[view, system, key] = n
    for (view, system, name), v in list(values.items()):
        if view == "inner":
            values["inner_minus_outer", system, name] = v - values["outer", system, name]
    for (view, system, name), v in list(values.items()):
        if system.startswith("literal_"):
            for k in ("boundary", "space"):
                change = values[view, system.replace("literal", k), name] - v
                values[view, system.replace("literal", k + "_minus_literal"), name] = change
    return values


def stratum(entry):
    return sum(entry[k]["literal"] != entry[k]["boundary"] for k in ("old", "new"))


def aggregate(rows):
    if not rows:
        raise ValueError("Missing cases")
    effects = [(g, stratum(v), pair_metrics((a, b, v))) for g, a, b, v in rows]
    for level in ("all", 0, 1, 2):
        subset = [(g, x) for g, n, x in effects if level == "all" or level == n]
        if not subset:
            continue
        for key in subset[0][1]:
            view, system, measure = key
            if level != "all" and measure not in ("both", "midpoint", "response"):
                continue
            samples = [(g, x[key], 1) for g, x in subset]
            a, b = paired_ci([(g, 0, 1) for g, _ in subset], samples, seed=20261227)
            yield dict(
                paths_changed=level,
                n=len(subset),
                groups=len({g for g, _ in subset}),
                view=view,
                path=system,
                measure=measure,
                mean=fmean(v for _, v, _ in samples),
                low=a,
                high=b,
                positive=sum(v > 0 for _, v, _ in samples),
                negative=sum(v < 0 for _, v, _ in samples),
                max_abs=max(abs(v) for _, v, _ in samples),
            )

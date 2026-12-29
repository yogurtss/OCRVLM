"""Paired contrasts at the two printed slots. One unit is one page, never one rollout."""

from collections import Counter, defaultdict
from itertools import permutations
from math import isclose, isfinite
from statistics import fmean, median

import numpy as np
from scipy.stats import binomtest

from .paired_blocks import holm
from .repeated_spelling import CASES


PRIMARY = ("own_second", "earlier_print", "later_print", "earlier_written", "matched_written",
           "matched_alternatives_O", "copied_error_O")
PREFIXES = ("O", "X")


def contributions(odds):
    """Average marginal differences over all orders of exactly the measured cache groups."""
    bits = [1, 2, 4] if len(odds) == 8 else [1, 2, 4, 8]
    if len(odds) != 2**len(bits) or not all(map(isfinite, odds)):
        raise ValueError("Incomplete key/value exchanges")
    pieces = defaultdict(list)
    for order in permutations(bits):
        mask = 0
        for bit in order:
            pieces[bit].append(odds[mask+bit] - odds[mask])
            mask += bit
    effects = {k: fmean(v) for k, v in pieces.items()}
    if not isclose(sum(effects.values()), odds[-1]-odds[0], abs_tol=1e-7):
        raise ValueError("Cache contributions did not sum to the joint effect")
    return dict(changed=effects[1], later=effects[2], prior=effects[4], memory=effects.get(8, 0),
                only_changed=odds[1]-odds[0], entire=odds[-1]-odds[0])


def classify(result, plan):
    words = {v: k for k, v in plan["forms"].items()}
    if "T" in plan["later"]:
        words[plan["later"]["T"]["control"]] = "T"
    return {k: words.get(v["word"], "?") for k, v in result["greedy"].items()}


def page(plan, series):
    """Cross the image factors while conditioning on exactly the same earlier history."""
    if set(series) != set(CASES) or len({tuple(r["grid"]) for r in series.values()}) != 1:
        raise ValueError("Expected all four cells on the same visual grid")
    matched = "T" in plan["later"]
    reads = {k: classify(v, plan) for k, v in series.items()}
    result = {}
    for metric in ("first", "word"):
        early = {k: v["early"][metric] for k, v in series.items()}
        later = {k: {h: x[metric] for h, x in v["later"].items()} for k, v in series.items()}
        values = dict(
            own_first=fmean(early["X"+b]-early["O"+b] for b in PREFIXES),
            later_print=fmean(early[b+"X"]-early[b+"O"] for b in PREFIXES),
            own_second=fmean(later[b+"X"][h]-later[b+"O"][h] for b in PREFIXES for h in PREFIXES),
            earlier_print=fmean(later["X"+b][h]-later["O"+b][h] for b in PREFIXES for h in PREFIXES),
            earlier_written=fmean(v["X"]-v["O"] for v in later.values()),
        )
        if matched:
            values["matched_written"] = fmean(v["X"]-v["T"] for v in later.values())
        for b in PREFIXES:
            pair = [a+b for a in PREFIXES]
            values["earlier_written_"+b] = fmean(later[k]["X"]-later[k]["O"] for k in pair)
            values["earlier_print_"+b] = fmean(later["X"+b][h]-later["O"+b][h] for h in PREFIXES)
            if matched:
                values["matched_written_"+b] = fmean(later[k]["X"]-later[k]["T"] for k in pair)
                values["matched_alternatives_"+b] = fmean(
                    series[k]["matched"]["X"][metric] - series[k]["matched"]["T"][metric] for k in pair
                )
        result[metric] = values

    result["generation"] = {}
    if matched:
        parts = [contributions(v["exchange"]["odds"]) for v in series.values()]
        result["cache"] = {k: fmean(p[k] for p in parts) for k in parts[0]}
        for b in PREFIXES:
            # X and T are both wrong at O. Only X is correct at X.
            for h, t, title in (("X", "T", "copied_error" if b == "O" else "followed"),
                                ("to_X", "to_T", "swap")):
                result["generation"][title+"_"+b] = fmean(
                    int(reads[a+b][p] == k) - int(reads[a+b][q] == k)
                    for a in PREFIXES for p, q, k in [(h, t, "X"), (t, h, "T")]
                )
    for b in PREFIXES:
        result["generation"]["more_X_"+b] = fmean(
            int(reads[a+b]["X"] == "X") - int(reads[a+b]["O"] == "X") for a in PREFIXES
        )
    return result, reads


def paired(values, seed):
    x = np.array(values, dtype=float)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("No observations or invalid page effect")
    positive, negative = int((x > 0).sum()), int((x < 0).sum())
    p = binomtest(positive, positive+negative).pvalue if positive+negative else 1.0
    samples = np.random.default_rng(seed).choice(x, (10000, len(x))).mean(axis=1)
    low, high = np.quantile(samples, [0.025, 0.975])
    return dict(n=len(x), mean=fmean(values), median=median(values), positive=positive,
                negative=negative, ties=len(x)-positive-negative, ci_low=float(low), ci_high=float(high),
                sign_p=float(p))


def summarize(model, samples, records, seed):
    if (not samples or len({s["page"] for s in samples}) != len(samples)
            or {s["key"] for s in samples} != records.keys()):
        raise ValueError("Mismatched pages")
    values, counts = defaultdict(list), defaultdict(Counter)
    audit = Counter(n=len(samples))
    errors = Counter()
    for sample in samples:
        plan, series = records[sample["key"]]
        if plan is None:
            if series:
                raise ValueError("Unexpected conditional output")
            audit["missing"] += 1
            continue
        parts, reads = page(plan, series)
        audit["available"] += 1
        audit["from_"+plan["source"]] += 1
        v = plan["later"]
        audit["same_length_OX"] += int(len(v["X"]["free"]) == len(v["O"]["free"]))
        stable = all(p["stable"] and p["prefix_match"]
                     for p in [plan["first"], *v.values(), *plan["matched"].values()])
        audit["stable"] += int(stable)
        audit["matched"] += int("T" in v)
        one = False
        if "T" in v:
            size = sum(i != j for i, j in zip(v["X"]["common"], v["T"]["common"], strict=True))
            if any(r["exchange"]["slots"][0] != size for r in series.values()):
                raise ValueError("Unexpected number of changed slots")
            one = size == 1
            audit["one_token"] += int(one)
        for case, row in series.items():
            for q in [row["early"], *row["later"].values(), *row.get("matched", {}).values()]:
                errors["causal"] = max(errors["causal"], q["causal_drift"])
            if "exchange" in row:
                for key in ("error", "split_drift"):
                    errors[key] = max(errors[key], row["exchange"][key])
            for kind in ("all", "matched") if "T" in v else ("all",):
                for history, found in reads[case].items():
                    counter = counts[kind, case, history]
                    counter[found] += 1
        criteria = {"all": True, "no_third": sample["count"] == 1, "one_token": one, "stable": stable}
        for subset, passed in criteria.items():
            if passed:
                for metric, terms in parts.items():
                    for effect, value in terms.items():
                        values[subset, metric, effect].append(value)
    rows = []
    for (subset, metric, effect), v in sorted(values.items()):
        key = subset == "all" and effect in PRIMARY and metric in ("first", "generation")
        rows.append(dict(model=model, subset=subset, metric=metric, effect=effect,
                         primary=key, **paired(v, seed)))
    freq = [dict(model=model, subset=k, case=c, history=h, n=sum(out.values()),
                 X=out["X"], O=out["O"], T=out["T"], other=out["?"])
            for (k, c, h), out in sorted(counts.items())]
    return rows, freq, dict(model=model, **audit, **errors)


def adjust(rows, models):
    selected = [r for r in rows if r["primary"]]
    expected = {(model, e) for model in models for e in PRIMARY}
    if len(selected) != len(expected) or {(r["model"], r["effect"]) for r in selected} != expected:
        raise ValueError("Incomplete primary family")
    for r, value in zip(selected, holm([v["sign_p"] for v in selected]), strict=True):
        r["p_holm"] = value
    return rows

"""Paired contrasts isolate continuation identity from word length and token count."""

from __future__ import annotations

from collections import defaultdict
import re
from statistics import fmean

import numpy as np

from ..data.future_context import STATES, CONTEXTS
from .stop_routes import decompose

BINS = {
    "clear": ("a", "b"),
    "faint": ("pale_a", "pale_b"),
    "balanced": ("balanced",),
    "hidden": ("hidden",),
}


def read_target(case, text):
    """Require the literal prefix and a whole English word, or a full Chinese target."""
    for i, target in enumerate(case.targets):
        edge = r"(?![A-Za-z])" if case.language == "en" else ""
        if re.match(re.escape(target) + edge, text.strip()):
            return 1 - 2 * i
    return 0


def analyze(case, record):
    """Yield category, endpoint, contrast and value. All signs favor word A in context A."""
    free = record["free"]
    outcomes = {k: [read_target(case, x["pred"]) for x in v] for k, v in free.items()}
    for level, states in BINS.items():
        ids = [STATES.index(s) for s in states]
        contrasts = defaultdict(list)
        has_labels = len(states) == 2
        for i, idx in enumerate(ids):
            state = STATES[idx]
            a = outcomes["a"][idx]
            b = outcomes["b"][idx]
            contrasts["greedy", "toward_context"].append((a - b) / 2)
            contrasts["greedy", "switch"].append(int(a == 1 and b == -1))
            contrasts["greedy", "reverse_switch"].append(int(a == -1 and b == 1))
            contrasts["greedy", "other"].append(((a == 0) + (b == 0)) / 2)
            for j, key in enumerate(("a", "b")):
                contrasts["greedy", "limit"].append(int(free[key][idx]["truncated"]))
                if has_labels:
                    condition = "match" if j == i else "conflict"
                    sign = 1 - 2 * i
                    g = outcomes[key][idx]
                    right = int(g == sign)
                    isolated = int(outcomes["isolated"][idx] == sign)
                    correct = int(free[key][idx]["pred"].strip() == case.sentence(i, j))
                    for tag, val in (
                        ("target", right),
                        ("sentence", correct),
                        ("opposite", int(g == -sign)),
                        ("isolated", isolated),
                        ("isolated_gain", isolated - right),
                        ("isolated_harm", int(right and not isolated)),
                    ):
                        contrasts["greedy", condition + "_" + tag].append(val)
            for field in ("word", "first"):
                v = dict(zip(CONTEXTS, record["odds"][state][field], strict=True))
                direct = v["a"] - v["b"]
                contrasts[field, "effect"].append(direct)
                for control in ("other", "mirror"):
                    val = v[control + "_a"] - v[control + "_b"]
                    contrasts[field, control].append(val)
                    contrasts[field, "effect_minus_" + control].append(direct - val)
                contrasts[field, "switch"].append(int(v["a"] > 0 > v["b"]))
                if has_labels:
                    sign = 1 - 2 * i
                    for j, key in enumerate(("a", "b")):
                        condition = "match" if j == i else "conflict"
                        raw = v[key] * sign
                        hidden = record["odds"]["hidden"][field][j] * sign
                        for name, x in dict(
                            odds=raw,
                            correct=int(raw > 0),
                            subtract=int(raw - hidden > 0),
                            half=int(raw - hidden / 2 > 0),
                            subtraction_gain=int(raw - hidden > 0) - int(raw > 0),
                            isolated=int(v["isolated"] * sign > 0),
                        ).items():
                            contrasts[field, condition + "_" + name].append(x)
            if state in record["routes"]:
                route = record["routes"][state]
                for field in ("first", "word"):
                    raw, early, late, both = route[field]
                    contrasts["visual_" + field, "total"].append(both - raw)
                    contrasts["visual_" + field, "early"].append(
                        ((early - raw) + (both - late)) / 2
                    )
                    contrasts["visual_" + field, "late"].append(((late - raw) + (both - early)) / 2)
                    contrasts["visual_" + field, "interaction"].append(both - late - early + raw)
                attribution = decompose(route["cache"]["odds"])
                for key, site in (
                    ("total", "total"),
                    ("image", "early"),
                    ("prompt", "late"),
                    ("history", "text"),
                    ("memory", "memory"),
                ):
                    if key in attribution:
                        contrasts["cache", site].append(attribution[key])
        if has_labels:
            for field in ("greedy", "first", "word"):
                key = "target" if field == "greedy" else "correct"
                contrasts[field, "match_minus_conflict"] = [
                    fmean(contrasts[field, "match_" + key])
                    - fmean(contrasts[field, "conflict_" + key])
                ]
        for (endpoint, test), values in contrasts.items():
            yield (level, endpoint, test), fmean(values)


def fidelity(record):
    routes = list(record["routes"].items())
    values = [
        abs(r[field][i] - record["odds"][state][field][j])
        for state, r in routes
        for field in ("first", "word")
        for (i, j) in ((0, 1), (3, 0))
    ]
    split = [
        abs(r["cache"]["odds"][i] - record["odds"][state]["first"][j])
        for state, r in routes
        for (i, j) in ((0, 1), (-1, 0))
    ]
    return dict(
        native=int(all(record["native"])),
        common=int(record["shared"] > 0),
        cache_identity=max(r["cache"]["identity"] for _, r in routes),
        shared_error=max(x["shared_max"] for x in record["odds"].values()),
        batch_drift=max(values),
        split_drift=max(split),
        min_columns=min(r["early"] for _, r in routes),
    )


def summary(pairs, *, draws=10000, seed=20261227):
    """Adjacent lexical pairs serve each other as controls. Resample the 24 pairs of pairs."""
    if not pairs or len({c.key for c, r in pairs}) != len(pairs):
        raise ValueError("Empty or repeated target")
    groups = defaultdict(list)
    keys = None
    for case, record in pairs:
        data = dict(analyze(case, record))
        if keys is None:
            keys = tuple(sorted(data))
        if keys != tuple(sorted(data)):
            raise ValueError("Inconsistent endpoints")
        groups[case.group].append([data[k] for k in keys])
    if any(len(v) != 2 for v in groups.values()):
        raise ValueError("Each unrelated continuation requires a partner")
    values = np.asarray([groups[k] for k in sorted(groups)], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite effects")
    x = values.mean(1)
    rng = np.random.default_rng(seed)
    # Each row is one bootstrap sample, represented by its group multiplicities.
    counts = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=draws)
    boot = counts @ x / len(groups)
    low, high = np.quantile(boot, [0.025, 0.975], axis=0)
    for i, (level, endpoint, test) in enumerate(keys):
        yield dict(
            condition=level,
            endpoint=endpoint,
            test=test,
            n=len(pairs),
            groups=len(groups),
            mean=float(x[:, i].mean()),
            low=float(low[i]),
            high=float(high[i]),
            positive=int((values[:, :, i] > 0).sum()),
            negative=int((values[:, :, i] < 0).sum()),
        )

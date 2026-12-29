"""Source-row and receiving-row contrasts, paired within each verified natural crop."""

from collections import defaultdict
import math

import numpy as np


def effects(tt, tb, bt, bb):
    """Return marginal source and placement effects. Their sum equals the diagonal."""
    return dict(
        source=(tt + tb - bt - bb) / 2,
        placement=(tt - tb + bt - bb) / 2,
        diagonal=tt - bb,
        interaction=(tt - tb - bt + bb) / 2,
    )


def contrasts(read):
    sign = -1 if read["reverse"] else 1
    rows = read["result"]
    values = {}
    for query in ("start", "mid", "end"):
        base = rows["reference"][query]
        shifts = {name: sign * (item[query] - base) for name, item in rows.items()}
        values["pixel", query] = rows["hide_top"][query] - rows["hide_bottom"][query]
        values["raw", query] = shifts["raw_t"] - shifts["raw_b"]
        for mode in ("matched", "rolled"):
            result = effects(*(shifts[mode + "_" + k] for k in ("tt", "tb", "bt", "bb")))
            for k, score in result.items():
                values[mode + "_" + k, query] = score
        for k in result:
            values["net_" + k, query] = (
                values["matched_" + k, query] - values["rolled_" + k, query]
            )
    for term, label in list(values):
        if label == "start":
            values[term, "direction"] = (values[term, "start"] - values[term, "end"]) / 2
    return values


def resample(groups, values, seed=20261226, draws=10000):
    """Share group indices across all queries. Weight every crop equally within each draw."""
    if values.ndim != 2 or len(groups) != len(values) or not groups or not np.isfinite(values).all():
        raise ValueError("Expected finite measurements paired with source groups")
    labels, index, counts = np.unique(groups, return_inverse=True, return_counts=True)
    totals = np.zeros((len(labels), values.shape[1]))
    np.add.at(totals, index, values)
    rng = np.random.default_rng(seed)
    samples = rng.integers(len(labels), size=(draws, len(labels)))
    weights = np.zeros((draws, len(labels)))
    np.add.at(weights, (np.arange(draws)[:, None], samples), 1)
    ratios = (weights @ totals) / (weights @ counts[:, None])
    return np.quantile(ratios, [0.025, 0.975], axis=0)


def summarize(items, suite, model):
    if not items or len({r["sample"] for r in items}) != len(items):
        raise ValueError("Missing or duplicated crop")
    groups = [r["group"] for r in items]
    expected = {(i, d) for i in (1, 2) for d in (False, True)}
    stats = defaultdict(list)
    diagnostics = defaultdict(list)
    for item in items:
        cases = {(r["count"], r["reverse"]): r for r in item["observations"]}
        if cases.keys() != expected or len(item["observations"]) != len(expected):
            raise ValueError("Missing or duplicate exchange")
        for count in (1, 2):
            pair = [cases[count, rev] for rev in (False, True)]
            forward, reverse = map(contrasts, pair)
            for key, x in forward.items():
                y = reverse[key]
                for name, value in zip(
                    ("restore", "inject", "average"), (x, y, (x + y) / 2), strict=True
                ):
                    stats[count, name, *key].append(value)
            for row in pair:
                ratios = list(row["ratios"].values())
                norms = row["source_norm"]
                if len(ratios) != 8 or len(norms) != 2 or any(
                    not math.isfinite(v) or v <= 0 for v in ratios + norms
                ):
                    raise ValueError("Invalid measured edit norms")
                diagnostics[count].append((
                    min(ratios), max(ratios), max(norms) / min(norms), row["identity"], row["drift"]
                ))
    data = np.asarray(list(stats.values()), dtype=float).T
    lo, hi = resample(groups, data)
    for j, (count, direction, term, query) in enumerate(stats):
        low, high, scale, identity, drift = np.array(diagnostics[count]).T
        yield dict(
            suite=suite, model=model, n=len(items), groups=len(set(groups)), rows=count,
            direction=direction, contrast=term, query=query,
            mean=data[:, j].mean(), low=lo[j], high=hi[j], positive=int((data[:, j] > 0).sum()),
            norm_min=low.min(), norm_max=high.max(), imbalance_median=np.median(scale),
            self_max=identity.max(), earlier_max=drift.max(),
        )

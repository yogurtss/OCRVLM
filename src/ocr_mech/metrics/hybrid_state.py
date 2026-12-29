"""Exact group-respecting and unrestricted marginal contributions of hybrid attention states."""

from itertools import permutations
from math import isclose
from statistics import fmean

import numpy as np

from .dataset_scores import paired_ci
from .stop_routes import decompose

KEYS = ("image", "prompt", "history", "convolution", "recurrent")
ORDERS = list(permutations(range(5)))
NESTED = [order for order in ORDERS if abs(order.index(3) - order.index(4)) == 1]


def collapsed(values):
    """Recover the exact four-group contrast by moving both state components together."""
    return [values[i if i < 8 else i + 16] for i in range(16)]


def contribution(values, orders):
    sums = dict.fromkeys(KEYS, 0.0)
    for order in orders:
        mask = 0
        for i in order:
            new = mask | (1 << i)
            sums[KEYS[i]] += (values[new] - values[mask]) / len(orders)
            mask = new
    if not isclose(sum(sums.values()), values[-1] - values[0], abs_tol=1e-6):
        raise ValueError("Missing marginal contributions")
    return sums


def allocate(values):
    if len(values) != 32 or not np.isfinite(values).all():
        raise ValueError("Need all 32 finite query scores")
    united = decompose(collapsed(values))
    main = contribution(values, NESTED)
    other = contribution(values, ORDERS)
    for k in ("image", "prompt", "history", "memory"):
        score = main["convolution"] + main["recurrent"] if k == "memory" else main[k]
        if not isclose(score, united[k], abs_tol=1e-6):
            raise ValueError("Grouping changed parent effect")
    interaction = fmean(
        values[k | 24] - values[k | 8] - values[k | 16] + values[k] for k in range(8)
    )
    return dict(
        total=united["total"],
        merged=united["memory"],
        **main,
        **{"flat_" + k: v for k, v in other.items()},
        state_difference=main["recurrent"] - main["convolution"],
        conv_first=values[8] - values[0],
        conv_last=values[31] - values[23],
        recurrent_first=values[16] - values[0],
        recurrent_last=values[31] - values[15],
        interaction=interaction,
    )


def summarize(rows, suite):
    if not rows or len({r["sample"] for r in rows}) != len(rows):
        raise ValueError("Missing or repeated hybrid trial")
    for name in ("start", "middle", "end"):
        items = [r["out"][name] for r in rows]
        values = [allocate(d["odds"]) for d in items]
        groups = [r["group"] for r in rows]
        for key in values[0]:
            scores = [v[key] for v in values]
            low, high = paired_ci(
                [(g, 0, 1) for g in groups],
                [(g, s, 1) for g, s in zip(groups, scores, strict=True)],
            )
            yield dict(
                suite=suite,
                model="ovis",
                query=name,
                n=len(groups),
                groups=len(set(groups)),
                test=key,
                mean=fmean(scores),
                low=low,
                high=high,
                positive=sum(v > 0 for v in scores),
                identity_max=max(item["identity"] for item in items),
                segmentation_max=max(item["segmentation"] for item in items),
                previous_drift=max(item["previous"] for item in items)
                if name != "middle"
                else None,
                kernel=max(item["kernel"] for item in items),
                min_tokens=min(item["intervening_tokens"] for item in items),
                max_tokens=max(item["intervening_tokens"] for item in items),
            )

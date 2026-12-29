"""Exact cache attribution at one query, with pair-level intervals."""

import math
from itertools import permutations

import numpy as np

from ..tracing.stop_routes import GROUPS
from .stop_probe import _estimate


def decompose(values):
    """Value of a coalition is log odds with those cache sites from the clean image."""
    if len(values) not in {8, 16} or not np.isfinite(values).all():
        raise ValueError("Expected a complete finite three or four factor design")
    keys = GROUPS if len(values) == 8 else (*GROUPS, "memory")
    top = len(values) - 1
    out = {"total": values[top] - values[0], "exposed": values[0], "clean": values[top]}
    for i, key in enumerate(keys):
        out[key + "_first"] = values[1 << i] - values[0]
        out[key + "_last"] = values[top] - values[top - (1 << i)]
        out[key] = 0.0
    for order in permutations(range(len(keys))):
        mask = 0
        for i in order:
            out[keys[i]] += (values[mask | 1 << i] - values[mask]) / math.factorial(len(keys))
            mask |= 1 << i
    if not math.isclose(sum(out[k] for k in keys), out["total"], abs_tol=1e-6):
        raise ValueError("Incomplete allocation")
    out["image_minus_history"] = out["image"] - out["history"]
    return out


def order_effects(views):
    """Log-odds costs of changing orientation versus changing the order of four pieces."""
    orig, rev, flip, both = [
        views[k]["log_odds"][0] for k in ("three_quarters", "reversed", "flipped", "mirror")
    ]
    return dict(
        flip=(flip - orig + both - rev) / 2,
        reverse=(rev - orig + both - flip) / 2,
        flip_minus_reverse=flip - rev,
        interaction=both - flip - rev + orig,
    )


def summarize_routes(records, model):
    if not records or len({r["target"] for r in records}) != len(records):
        raise ValueError("Missing or repeated target")
    n = len(records)
    for name in records[0]["views"]:
        views = [r["views"][name] for r in records]
        values = [decompose(v["log_odds"]) for v in views]
        for key in values[0]:
            yield dict(
                model=model,
                view=name,
                test=key,
                n=n,
                **_estimate([v[key] for v in values]),
            )
        if len({len(v["greedy_stop"]) for v in views}) != 1:
            raise ValueError("Inconsistent cache groups")
        for m in range(len(views[0]["greedy_stop"])):
            yield dict(
                model=model,
                view=name,
                test=f"stops_{m}",
                n=n,
                **_estimate([float(v["greedy_stop"][m]) for v in views]),
            )
    effects = [order_effects(r["views"]) for r in records]
    for key in effects[0]:
        yield dict(model=model, view="order", test=key, n=n, **_estimate([e[key] for e in effects]))

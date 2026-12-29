"""Separate continued use of margin pixels from responses to the first few IDs."""

from __future__ import annotations

from collections import Counter
from statistics import fmean

import numpy as np

from ..data.margin_halves import VIEWS
from .stop_probe import _estimate


def arrays(path, measure):
    refs = np.asarray(path["tokens"])
    values = path["measures"]
    if len(refs) < 6 or set(values) != set(VIEWS):
        raise ValueError("Incomplete margin controls")
    if measure == "logp":
        result = {k: np.asarray(values[k]["logp"], dtype=float) for k in VIEWS}
    elif measure == "top":
        result = {k: np.asarray(values[k]["top"]) for k in VIEWS}
    else:
        raise ValueError("Unknown continuation score")
    if any(x.shape != refs.shape or not np.isfinite(x).all() for x in result.values()):
        raise ValueError("Invalid next-token observations")
    if measure == "top":
        return {k: (v == refs).astype(float) for k, v in result.items()}
    return result


def contrasts(path, key, measure):
    if key not in ("a", "b"):
        raise ValueError("Expected source a or b")
    values = arrays(path, measure)
    own, other = ("a", "b") if key == "a" else ("b", "a")
    exact, wrong = own + own, other + other
    left, right = own + other, other + own
    mirror_exact = values["mirror_" + exact]
    mirror_diff = mirror_exact - values["mirror_" + wrong]
    whole = values[exact] - values[wrong]
    halves = values[left] - values[right]
    mirror = values["mirror_" + left] - values["mirror_" + right]
    k = len(halves) // 3

    def interaction(x, t=0):
        early, late = x[t:k], x[-k:len(x) - t]
        return (early.mean() - late.mean()) / 2

    out = dict(
        first=whole[0], later=whole[1:].mean(), after_four=whole[4:].mean(),
        aligned=values[exact].mean(), other=values[wrong].mean(), blank=values["blank"].mean(),
        source=whole.mean(), source_vs_blank=(values[exact] - values["blank"]).mean(),
        mirror_source=mirror_diff.mean(), source_adjusted=(whole - mirror_diff).mean(),
        early_left_minus_right=halves[:k].mean(), late_left_minus_right=halves[-k:].mean(),
        interaction=interaction(halves), mirror_interaction=interaction(mirror),
        adjusted=interaction(halves - mirror), trimmed=interaction(halves, 1),
    )
    if len(halves) > 8:
        out["after_eight"] = whole[8:].mean()
    return out


def evaluate(item, history):
    """Keep omissions explicit. Never treat a short or invalid reference as a miss."""
    result = {}
    paths = item["histories"][history]
    if set(paths) != {"a", "b"}:
        raise ValueError("Need both references")
    for key, path in paths.items():
        if "excluded" in path:
            if path["excluded"] not in {"encoding", "short"}:
                raise ValueError("Unknown exclusion")
            result[key] = dict(reason=path["excluded"])
            continue
        x, y = (path["measures"][v] for v in ("aa", "repeat"))
        error = max(abs(a - b) for a, b in zip(x["logp"], y["logp"], strict=True))
        flips = sum(a != b for a, b in zip(x["top"], y["top"], strict=True))
        result[key] = dict(
            reason="", size=len(path["tokens"]), duplicate_max=error, duplicate_flips=flips,
            logp=contrasts(path, key, "logp"), top=contrasts(path, key, "top"),
        )
    return result


def summarize(pairs, history):
    """Pair first, then bootstrap pairs. Each host and both sources remain together."""
    if not pairs or any(len(p) != 2 for p in pairs):
        raise ValueError("Both host directions are required")
    trials = [[evaluate(entry, history) for entry in pair] for pair in pairs]
    flat = [host[key] for p in trials for host in p for key in ("a", "b")]
    counts = Counter(z["reason"] for z in flat)
    eligible = [z for z in flat if not z["reason"]]
    header = dict(
        history=history, scheduled=len(pairs), references=len(flat), encoding=counts["encoding"],
        short=counts["short"], duplicate_max=max((z["duplicate_max"] for z in eligible), default=0),
        duplicate_flips=sum(z["duplicate_flips"] for z in eligible),
    )
    if not eligible:
        raise ValueError("No continuation scores")
    for measure in ("logp", "top"):
        names = sorted(set().union(*(z[measure].keys() for z in eligible)))
        for name in names:
            matched = [
                p for p in trials if all(
                    not z["reason"] and name in z[measure] for h in p for z in h.values()
                )
            ]
            for source, order in (("all", "ab"), ("original", "a"), ("moved", "b")):
                values = [
                    fmean(h[key][measure][name] for h in p for key in order) for p in matched
                ]
                yield dict(
                    **header, measure=measure, metric=name, source=source, pairs=len(values),
                    **(_estimate(values) if values else {}),
                )

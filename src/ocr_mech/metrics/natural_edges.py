"""Signed within-image effects with a common file-block bootstrap."""

from statistics import fmean

from ..data.natural_edges import CONDITIONS
from .dataset_scores import paired_ci
from .stop_routes import decompose


def summarize(records, model, suite, counts):
    if not records or len(records) != counts["both_edges"]:
        raise ValueError("Missing natural edge records")
    if len({r["sample_id"] for r in records}) != len(records):
        raise ValueError("Repeated natural edge record")
    samples = [r for r in records if not r.get("excluded")]
    if not samples:
        raise ValueError("No complete records")
    groups = [r["group"] for r in samples]
    meta = dict(model=model, suite=suite, **counts, groups=len(set(groups)), n=len(samples))

    def estimate(values):
        pairs = [(g, v, 1) for g, v in zip(groups, values, strict=True) if v is not None]
        if not pairs:
            return dict(n=0)
        lo, hi = paired_ci([(g, 0, 1) for g, _, _ in pairs], pairs)
        return dict(
            n=len(pairs),
            mean=fmean(v for _, v, _ in pairs),
            low=lo,
            high=hi,
            positive=sum(v > 0 for _, v, _ in pairs),
        )

    for which in ("start", "interior", "end", "first_correct", "ends"):
        data = [r["observed"] for r in samples]
        for condition in CONDITIONS:
            vals = [v[condition][which] for v in data]
            yield dict(meta, query=which, test=condition, **estimate(vals))
        for test, left, right in (
            ("contrast", "hide_bottom", "hide_top")
            if which in {"end", "ends"}
            else ("contrast", "hide_top", "hide_bottom"),
            ("restored", "hide_both", "original"),
        ):
            vals = [
                v[left][which] - v[right][which] if v[left][which] is not None else None
                for v in data
            ]
            yield dict(meta, query=which, test=test, **estimate(vals))

    for query in ("start", "end"):
        flows = [decompose(r[query]["log_odds"]) for r in samples]
        errors = [
            abs(r[query]["log_odds"][j] - r["observed"][view][query])
            for r in samples
            for j, view in ((0, "original"), (-1, "hide_both"))
        ]
        if query == "start" and any(r["history"] != 0 for r in flows):
            raise ValueError("Unexpected history before the first output token")
        for key in flows[0]:
            vals = [r[key] for r in flows]
            yield dict(
                meta,
                query=query,
                test="cache_" + key,
                identity_max=max(r[query]["identity_max"] for r in samples),
                full_drift_max=max(errors),
                full_drift_mean=fmean(errors),
                **estimate(vals),
            )

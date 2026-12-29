"""Reconstruct end-to-end cost ratios with paired document resampling."""

from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
from math import isclose, isfinite

import numpy as np


METHODS = (
    "baseline",
    "line_prefilter",
    "center_read",
    "clipped_line",
    "cover_lines",
    "clipped_both",
    "filtered_fields",
    "spanning_line",
    "spanning_fields",
)
GRID_METHODS = ("baseline", "spanning_line", "spanning_fields", "grid_line", "grid_fields")


def ratio_interval(pairs, draws=10000):
    if not pairs or draws < 1:
        raise ValueError("Need paired timings and at least one draw")
    grouped = defaultdict(lambda: [0.0, 0.0])
    for g, before, after in pairs:
        if not (isfinite(before) and isfinite(after) and min(before, after) > 0):
            raise ValueError("Times must be finite and positive")
        grouped[g][0] += before
        grouped[g][1] += after
    a, b = np.array([grouped[k] for k in sorted(grouped)]).T
    rng = np.random.default_rng(20261227)
    idx = rng.integers(len(a), size=(draws, len(a)))
    sample = b[idx].sum(1) / a[idx].sum(1)
    low, high = np.quantile(sample, [0.025, 0.975])
    return float(b.sum() / a.sum()), float(low), float(high)


def summarize(data, rows, systems, *, grid=False):
    """Both repetitions, actual outputs and original run required for every method."""
    methods = GRID_METHODS if grid else METHODS
    ids = {r["sample_id"]: r["group_id"] for r in rows}
    if not ids or len(ids) != len(rows) or set(data["methods"]) != set(methods):
        raise ValueError("Missing methods or invalid sampling units")
    if data["repeats"] != 2 or data["per_task"] != len(ids):
        raise ValueError("Unexpected timing design")
    entries = {}
    for r in data["measurements"]:
        key = r["sample_id"], r["method"], r["repeat"]
        if r["task"] != "text" or key in entries:
            raise ValueError("Repeated or non-text request")
        entries[key] = r
    if set(entries) != {(k, m, j) for k in ids for m in methods for j in range(2)}:
        raise ValueError("Unmatched measurements")
    for method in methods:
        pairs, stats = [], defaultdict(int)
        by_round = [[], []]
        for key, group in ids.items():
            expected = sha256(systems[method][key]["pred"].encode()).hexdigest()
            stats["at_limit"] += int(systems["baseline"][key]["at_limit"])
            stats["unstable_rows"] += int(
                entries[key, method, 0]["pred_sha256"] != entries[key, method, 1]["pred_sha256"]
            )
            for j, timing in enumerate(by_round):
                old, new = entries[key, "baseline", j], entries[key, method, j]
                changed = old["pred_sha256"] != new["pred_sha256"]
                if (
                    old["pred_sha256"] != new["base_sha256"]
                    or old["output_tokens"] != new["tokens"]
                    or changed != new["triggers"]
                ):
                    raise ValueError("Invalid pairing to baseline")
                stats["changed_requests"] += int(changed)
                stats["disagree_requests"] += int(expected != new["pred_sha256"])
                timing.append((old["seconds"], new["seconds"]))
                pairs.append((group, old["seconds"], new["seconds"]))
        ratio, low, high = ratio_interval(pairs)
        duration = np.asarray([b for _, _, b in pairs]) * 1e3
        rec = data["summary"]["text"][method]
        q50, q95 = map(float, np.quantile(duration, [0.5, 0.95]))
        if not (
            rec["changes"] == stats["changed_requests"]
            and rec["n"] == len(pairs)
            and isclose(ratio, rec["ratio"])
            and isclose(q50, rec["median_ms"])
            and isclose(q95, rec["p95_ms"])
        ):
            raise ValueError("Inconsistent timing summary")
        ratios = [sum(b for _, b in batch) / sum(a for a, _ in batch) for batch in by_round]
        yield dict(
            method=method,
            rows=len(rows),
            groups=len(set(ids.values())),
            requests=len(pairs),
            **stats,
            mean_ms=float(duration.mean()),
            median_ms=q50,
            p95_ms=q95,
            max_ms=float(duration.max()),
            ratio=ratio,
            low=low,
            high=high,
            first=ratios[0],
            second=ratios[1],
        )

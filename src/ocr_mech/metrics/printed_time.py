"""Match complete printed-block requests by sample and repeat before timing comparisons."""

from collections import defaultdict
from hashlib import sha256

import numpy as np

from .dataset_scores import DATASETS
from .frozen_time import ratio_interval
from .mini_cases import LOCAL


METHODS = ("baseline", "printed_agreement", "every_word")


def fingerprint(base, edits):
    """Check both the final transcript and the location of each accepted edit."""
    changes = sorted(
        (e["start"], e["end"], e["old"], e["new"], tuple(e["box"])) for e in edits
    )
    return sha256(repr((base, changes)).encode()).hexdigest()


def summarize(selected, observations, expected):
    batches = defaultdict(dict)
    for row in selected:
        batches[row["source"]][row["sample_id"]] = row["group_id"]
    records = {(r["key"], r["method"], r["repeat"]): r for r in observations}
    indices = {(r["sample_id"], m, j) for r in selected for m in METHODS for j in range(2)}
    if not selected or len(indices) != 6 * len(selected) or len(records) != len(observations):
        raise ValueError("Missing or repeated timing inputs")
    if set(records) != indices:
        raise ValueError("Unmatched requests")
    for source, groups in batches.items():
        for method in METHODS:
            pairs, full, duration = [], [], []
            checks = mismatches = drift = base_drift = 0
            for k, group in groups.items():
                target = expected[k]["baseline" if method == "baseline" else "printed_agreement"]
                drift += records[k, method, 0]["result"] != records[k, method, 1]["result"]
                for j in range(2):
                    base, current, every = (records[k, m, j] for m in ("baseline", method, "every_word"))
                    elapsed = current["seconds"]
                    pairs.append((group, base["seconds"], elapsed))
                    full.append((group, every["seconds"], elapsed))
                    checks += current["checked"]
                    mismatches += current["result"] != target
                    base_drift += current["base"] != base["result"]
                    duration.append(elapsed * 1000)
            ratio, low, high = ratio_interval(pairs)
            relative, lo, hi = ratio_interval(full)
            yield dict(
                dataset=(DATASETS | LOCAL)[source], method=method, n=len(groups),
                groups=len(set(groups.values())), requests=len(duration),
                checked=checks, disagree_requests=mismatches,
                base_drift=base_drift, unstable_rows=drift,
                mean_ms=float(np.mean(duration)), median_ms=float(np.median(duration)),
                p95_ms=float(np.quantile(duration, .95)), max_ms=max(duration),
                ratio=ratio, low=low, high=high,
                vs_every=relative, vs_every_low=lo, vs_every_high=hi,
            )

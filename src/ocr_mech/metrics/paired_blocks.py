"""Groupwise paired exchanges on raw edit counts, with an explicit family of contrasts."""

from collections import Counter
from fractions import Fraction
from math import isfinite

from .dataset_scores import line_counts


def exchange(differences):
    """Exact two-sided tail, conditional on independent fair signs for nonzero units."""
    values = list(differences)
    if not values or any(type(x) is not int for x in values):
        raise ValueError("Expected one integer edit difference per group")
    observed = abs(sum(values))
    if not observed:
        return Fraction(1)
    # Subsets with sum <= (total - observed)/2 form one tail. The other is symmetric.
    weights = [abs(x) for x in values if x]
    limit = (sum(weights) - observed) // 2
    ways = Counter({0: 1})
    for step in weights:
        ways.update({i + step: n for i, n in ways.items() if i + step <= limit})
    return Fraction(2 * sum(ways.values()), 2 ** len(weights))


def holm(probabilities):
    """Step-down family adjustment in original order, allowing dependent comparisons."""
    if not probabilities or any(not isfinite(p) or not 0 <= p <= 1 for p in probabilities):
        raise ValueError("Expected valid probabilities")
    n = len(probabilities)
    adjusted = [None] * n
    running = 0
    for j, i in enumerate(sorted(range(n), key=probabilities.__getitem__)):
        running = max(running, min(1, (n - j) * probabilities[i]))
        adjusted[i] = running
    return adjusted


def block_gain(rows, before, after):
    """Sum within each group before exchanging systems. Never drop equal or capped reads."""
    keys = {r["sample_id"] for r in rows}
    if not rows or len(keys) != len(rows) or keys != before.keys() or keys != after.keys():
        raise ValueError("Expected identical complete line sets")
    savings = Counter()
    chars = left = right = 0
    for row in rows:
        key, ref, group = row["sample_id"], row["gt"], row["group_id"]
        if not group:
            raise ValueError("Missing paired group")
        size, _, a, *_ = line_counts(ref, before[key]["pred"])
        b = line_counts(ref, after[key]["pred"])[2]
        chars += size
        left += a
        right += b
        savings[group] += a - b
    values = list(savings.values())
    best = max(0, max(values))
    return dict(
        n=len(rows), groups=len(values), chars=chars, before=left, after=right,
        saved=left - right, gain=(left - right) / chars,
        wins=sum(v > 0 for v in values), losses=sum(v < 0 for v in values),
        ties=values.count(0), best=best, saved_without_best=left - right - best,
        probability=exchange(values),
    )

"""Observed row losses and a group-level sign test, with models kept paired."""

from __future__ import annotations

import numpy as np
from scipy.stats import beta, binomtest

from .dataset_scores import line_counts


def holm(probabilities):
    raw = np.asarray(probabilities, dtype=float)
    if (
        raw.ndim != 1 or not len(raw) or not np.isfinite(raw).all()
        or raw.max() > 1 or raw.min() < 0
    ):
        raise ValueError("Invalid sign probabilities")
    order = raw.argsort()
    out = np.empty_like(raw)
    out[order] = np.minimum(
        1, np.maximum.accumulate(raw[order] * np.arange(len(raw), 0, -1))
    )
    return out.tolist()


def upper_loss(losses, n, family):
    """One-sided upper bound on the probability of a group with any exact-match loss."""
    if family < 1 or not 0 <= losses <= n:
        raise ValueError("Invalid loss counts")
    if not n:
        return None
    if n == losses:
        return 1.0
    return float(beta.isf(0.05 / family, losses + 1, n - losses))


def counts(row_list, methods, outputs):
    """All rows and all three models, with unchanged reference transcription."""
    ids = [r["sample_id"] for r in row_list]
    if not ids or len(set(ids)) != len(ids) or len(outputs) != 3:
        raise ValueError("Need distinct rows and three models")
    for model, table in outputs.items():
        for key in methods:
            if key not in table or set(table[key]) != set(ids):
                raise ValueError(f"Missing comparison {model}/{key}")
    return {
        key: np.array([
            [line_counts(r["gt"], table[key][r["sample_id"]]["pred"])[2] for r in row_list]
            for table in outputs.values()
        ], dtype=int) for key in methods
    }


def group_stats(before, after, group):
    saved = before - after
    sums = np.bincount(group, weights=saved)
    eligible = int(np.unique(group[before == 0]).size)
    lost = (before == 0) & (after > 0)
    harmed = int(np.unique(group[lost]).size)
    up, down = int((sums > 0).sum()), int((sums < 0).sum())
    p = binomtest(up, up + down).pvalue if up + down else 1.0
    return dict(
        before=int(before.sum()), after=int(after.sum()), saved=int(saved.sum()),
        wins=int((saved > 0).sum()), losses=int((saved < 0).sum()),
        perfect=int((before == 0).sum()), harmed=int(lost.sum()),
        rescued=int(((before > 0) & (after == 0)).sum()),
        winning_groups=up, losing_groups=down, eligible_groups=eligible, harmed_groups=harmed,
        sign_p=float(p),
    )


def shared(before, after):
    """Images shared by models are counted once. Never treat checkpoints as replicates."""
    gain = before - after
    wins, losses = (gain > 0).sum(0), (gain < 0).sum(0)
    some, bad = wins > 0, losses > 0
    return dict(
        any_improve=int(some.sum()), two_improve=int((wins >= 2).sum()),
        all_improve=int((wins == 3).sum()), any_worse=int(bad.sum()),
        all_worse=int((losses == 3).sum()), conflicting=int((some & bad).sum()),
        any_harm=int(((before == 0) & (after > 0)).any(0).sum()),
        all_exact=int((before == 0).all(0).sum()),
        all_exact_lost=int(((before == 0).all(0) & (after > 0).any(0)).sum()),
    )


def evaluate(rows, outputs, pairs):
    if not pairs or len(set(pairs)) != len(pairs):
        raise ValueError("Specify unique method comparisons")
    totals = counts(rows, sorted({m for p in pairs for m in p}), outputs)
    labels, ids = np.unique([r["group_id"] for r in rows], return_inverse=True)
    n = sum(len(r["gt"]) for r in rows)
    for ref, method in pairs:
        previous, current = totals[ref], totals[method]
        common = shared(previous, current)
        for i, model in enumerate(outputs):
            stats = group_stats(previous[i], current[i], ids)
            yield dict(
                reference=ref, method=method, model=model, n=len(rows), groups=len(labels),
                chars=n, gain=stats["saved"] / n, **stats, **common,
            )


def adjusted(results):
    """One family per evaluation batch, including all listed methods and datasets."""
    adjusted_p = holm([r["sign_p"] for r in results])
    for row, p in zip(results, adjusted_p, strict=True):
        yield dict(
            **row, family_size=len(results), holm_p=p,
            loss_upper=upper_loss(row["harmed_groups"], row["eligible_groups"], len(results)),
        )

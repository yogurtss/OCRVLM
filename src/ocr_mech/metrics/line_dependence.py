"""Paired sensitivities to repeated transcriptions and line-level error tails."""

from __future__ import annotations

import numpy as np

from ..interventions.line_scope import letters
from .dataset_scores import line_counts


def shared_phrases(references: list[str], width: int = 8) -> list[int]:
    """Connected components by shared contiguous NFKC letters/digits, including Han."""
    if width < 1:
        raise ValueError("Use positive phrase length")
    parent = list(range(len(references)))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    previous = {}
    for i, text in enumerate(references):
        compact = letters(text)
        for j in range(len(compact) - width + 1):
            old = previous.setdefault(compact[j : j + width], i)
            a, b = root(old), root(i)
            parent[max(a, b)] = min(a, b)
    return [root(i) for i in range(len(references))]


def _indices(keys):
    labels, encoded, counts = np.unique(keys, return_inverse=True, return_counts=True)
    return len(labels), encoded.reshape(-1), int(counts.max())


def _weights(rng, n, count):
    indices = rng.integers(n, size=(count, n))
    offsets = n * np.arange(count)[:, None]
    return np.bincount((indices + offsets).ravel(), minlength=count * n).reshape(count, n)


def uncertainty(blocks, phrases, total, gains, *, draws=10000, seed=20261226):
    """Resample blocks, shared text, and their independent product for all methods.

    Columns of gains are paired reductions in edit count. In sparse crossed
    populations product draws can miss every observed cell. Report their count.
    """
    total, gains = np.asarray(total), np.asarray(gains)
    if not len(blocks) or draws <= 0 or gains.ndim != 2 or not gains.shape[1]:
        raise ValueError("Need paired methods, samples and positive draws")
    if not (len(blocks) == len(phrases) == len(total) == len(gains)):
        raise ValueError("Block, phrase, size and gain axes must match")
    if total.ndim != 1 or np.any(total <= 0):
        raise ValueError("Every reference must have positive length")
    left, a, largest = _indices(blocks)
    right, b, longest = _indices(phrases)
    spec = dict(blocks=left, max_block=largest, phrases=right, max_phrase=longest)
    paired = np.column_stack((total, gains)).astype(np.float64)
    rng = np.random.default_rng(seed)
    ratios = {"block": [], "phrase": [], "crossed": []}
    for start in range(0, draws, 256):
        count = min(256, draws - start)
        x = _weights(rng, left, count)[:, a]
        y = _weights(rng, right, count)[:, b]
        for name, w in (("block", x), ("phrase", y), ("crossed", x * y)):
            totals = w.astype(np.float64) @ paired
            present = totals[totals[:, 0] > 0]
            ratios[name].append(present[:, 1:] / present[:, :1])
    results = [dict(spec) for _ in range(gains.shape[1])]
    for name, samples in ratios.items():
        matrix = np.concatenate(samples)
        if not len(matrix):
            raise ValueError(f"Empty resamples for {name}")
        bounds = np.quantile(matrix, [0.025, 0.975], axis=0)
        for result, (low, high) in zip(results, bounds.T, strict=True):
            result[name + "_low"] = float(low)
            result[name + "_high"] = float(high)
            result[name + "_draws"] = len(matrix)
    return results


def tails(sizes, before, after):
    """Report the same edit differences under several treatments of the long tail."""
    sizes, before, after = map(np.asarray, (sizes, before, after))
    if not (len(sizes) == len(before) == len(after) and len(sizes)):
        raise ValueError("Need paired lines")
    if np.any(sizes <= 0) or np.any(before < 0) or np.any(after < 0):
        raise ValueError("Invalid character counts")
    diff = before - after
    n = sizes.sum()
    limited = np.minimum(before, sizes) - np.minimum(after, sizes)
    # Trim on the maximum loss across the two observed arms, retaining ties
    # according to manifest order. This is a sensitivity check, not a new metric.
    order = np.argsort(-np.maximum(before, after) / sizes, kind="stable")
    kept = order[min(len(order) - 1, (len(order) + 99) // 100) :]
    return dict(
        n=len(sizes),
        chars=int(n),
        before=int(before.sum()),
        after=int(after.sum()),
        saved=int(diff.sum()),
        gain=float(diff.sum() / n),
        limited=float(limited.sum() / n),
        per_line=float(np.mean(diff / sizes)),
        trim_n=len(sizes) - len(kept),
        trim=float(diff[kept].sum() / sizes[kept].sum()),
        best_line=max(0, int(max(diff))),
        worst_line=min(0, int(min(diff))),
        wins=int((diff > 0).sum()),
        losses=int((diff < 0).sum()),
        rescued=int(((before > 0) & (after == 0)).sum()),
        harmed=int(((after > 0) & (before == 0)).sum()),
    )


def evaluate_lines(rows, systems, pairs, **kwargs):
    """No prediction is modified or chosen using ground truth."""
    keys = [r["sample_id"] for r in rows]
    if not pairs or not keys or len(set(keys)) != len(keys):
        raise ValueError("Empty comparisons, missing data or duplicate ID")
    targets = [r["gt"] for r in rows]
    groups = [r["group_id"] for r in rows]
    texts = shared_phrases(targets)
    names = {name for a, b in pairs for name in (a, b)}
    sizes = np.array([len(gt) for gt in targets])
    edits = {
        name: np.array(
            [line_counts(r["gt"], systems[name][r["sample_id"]]["pred"])[2] for r in rows]
        )
        for name in names
    }
    gains = np.column_stack([edits[a] - edits[b] for a, b in pairs])
    checks = uncertainty(groups, texts, sizes, gains, **kwargs)
    for (ref, name), check in zip(pairs, checks, strict=True):
        old, new = edits[ref], edits[name]
        values = tails(sizes, old, new)
        for axis, labels in (("block", groups), ("phrase", texts)):
            _, index, _ = _indices(labels)
            contribution = np.bincount(index, weights=old - new)
            amount = np.bincount(index, weights=sizes)
            values[axis + "_wins"] = int((contribution > 0).sum())
            values[axis + "_losses"] = int((contribution < 0).sum())
            values[axis + "_best"] = max(0, int(max(contribution)))
            if len(contribution) > 1:
                values[axis + "_min_leave_one"] = float(
                    np.min((values["saved"] - contribution) / (values["chars"] - amount))
                )
        yield dict(reference=ref, method=name, **values, **check)

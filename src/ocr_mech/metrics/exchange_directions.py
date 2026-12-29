"""Disentangle host and donor concordance within a reciprocal margin exchange."""

from __future__ import annotations

from math import comb

from .line_overlap import tokens


def witnesses(read, labels, target, donor, other, checks, condition):
    """Keep every identifying 4-gram, including those after the first match."""
    if condition not in {"swapped", "swapped_reflected"}:
        raise ValueError("Expected an exchange or its reflection")
    reserved = {w for i in other for w in tokens(labels[i])}
    own = set(tokens(labels[target])) - reserved
    incoming = set(tokens(labels[donor])) - reserved
    first = (own - incoming) & set(tokens(read["original"]["pred"]))
    last = (incoming - own) & set(tokens(read[condition]["pred"]))
    if (
        int(bool(first)) != checks["original"]["own"]
        or int(bool(last)) != checks[condition]["alien"]
    ):
        raise ValueError("Recomputed four-gram witnesses disagree with the original score")
    return first, last


def two_sided(a, b):
    """Symmetric two-sided binomial tail on the exclusive pairs."""
    if a < 0 or b < 0:
        raise ValueError("Negative number of pairs")
    n = a + b
    if not n:
        return None
    return min(1, sum(comb(n, i) for i in range(min(a, b) + 1)) / 2 ** (n - 1))


def summarize(pairs):
    """Each pair uses the two directions. A donor is now on the opposite host."""
    if not pairs or not all(len(p) == 2 for p in pairs):
        raise ValueError("Both directions of at least one reciprocal exchange are required")
    absent = double = source = host = neither = both = repeated = common = 0
    for (left, swapped_left), (right, swapped_right) in pairs:
        for old, moved in ((left, swapped_right), (right, swapped_left)):
            repeated += int(bool(old and moved))
            common += int(bool(old & moved))
        if not left and not right:
            absent += 1
        elif left and right:
            double += 1
        elif swapped_left and swapped_right:
            both += 1
        elif not swapped_left and not swapped_right:
            neither += 1
        elif bool(left) == bool(swapped_right):
            source += 1
        else:
            host += 1
    n = source + host + neither + both
    return dict(
        pairs=len(pairs), absent=absent, double=double, one=n,
        follows_ink=source, follows_host=host, both=both, neither=neither,
        excess=(source - host) / n if n else None,
        p_symmetry=two_sided(source, host),
        repeated_source=repeated, shared_4gram=common,
    )


def target_changes(observations, condition):
    """Identify target misses hidden by offsetting gains in the same set of images."""
    if not observations:
        raise ValueError("A paired comparison needs observations")
    before, after = zip(*[
        (row["original"]["target"], row[condition]["target"]) for row in observations
    ], strict=True)
    if any(k not in (0, 1) for k in (*before, *after)):
        raise ValueError("Expected binary target hits")
    return dict(
        both_target=sum(a * b for a, b in zip(before, after, strict=True)),
        lost=sum(a > b for a, b in zip(before, after, strict=True)),
        gained=sum(a < b for a, b in zip(before, after, strict=True)),
        no_target=sum(not (a or b) for a, b in zip(before, after, strict=True)),
    )

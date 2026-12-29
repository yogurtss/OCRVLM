"""Exact length-matched reference distributions for ending a frozen text sequence."""

from collections import Counter
from fractions import Fraction
from math import prod


def allocations(capacities, endings):
    """Uniform feasible permutations of labelled endings under nested upper bounds.

    Entries with the same length can be exchanged. Each row reports probabilities by
    length. Sorting by capacity makes every previously chosen ending eligible at the
    next row. The number of options is therefore fixed independently of those choices.
    """
    if len(capacities) != len(endings):
        raise ValueError("Length lists differ")
    if any(type(i) is not int or i < 0 for i in (*capacities, *endings)):
        raise ValueError("Use nonnegative integer lengths")
    counts = Counter(endings)
    remaining = dict(counts)
    result = [{} for _ in capacities]
    choices = []
    for j, i in enumerate(sorted(range(len(capacities)), key=capacities.__getitem__)):
        keys = [k for k in counts if k <= capacities[i]]
        n = sum(counts[k] for k in keys) - j
        if n <= 0:
            raise ValueError("No feasible assignment")
        choices.append(n)
        for k in keys:
            if remaining[k]:
                p = Fraction(remaining[k], n)
                result[i][k] = p
                remaining[k] -= p
        if sum(result[i].values()) != 1:
            raise ArithmeticError("Unnormalized assignment")
    if any(remaining.values()):
        raise ArithmeticError("Lost length mass")
    return result, prod(choices)


def matched(lengths, cuts, *, trimmed=False, fixed=None):
    """Keep all observed lengths. Optionally keep the exact subset cut short."""
    if fixed is None:
        fixed = [False] * len(lengths)
    triples = list(zip(lengths, cuts, fixed, strict=True))
    if any(type(x) is not int or type(y) is not int or not 0 <= y <= x
           for x, y, _ in triples):
        raise ValueError("Invalid length or attempted extension")
    result = [{k: Fraction(1)} for k in cuts]
    rows = [i for i, (x, y, flag) in enumerate(triples) if not flag and (not trimmed or y < x)]
    p, _ = allocations([lengths[i]-int(trimmed) for i in rows], [cuts[i] for i in rows])
    for i, pr in zip(rows, p, strict=True):
        result[i] = pr
    marginal = Counter()
    for i, pr in enumerate(result):
        if not pr.get(cuts[i]) or max(pr) > lengths[i]:
            raise ArithmeticError("Own stopping time must be feasible")
        if trimmed and any((k < lengths[i]) != (cuts[i] < lengths[i]) for k in pr):
            raise ArithmeticError("Changed which responses are shortened")
        marginal.update(pr)
    if marginal != Counter(cuts):
        raise ArithmeticError("Length histogram changed")
    return result

from fractions import Fraction
from itertools import product

import pytest

from ocr_mech.metrics.paired_blocks import block_gain, exchange, holm


@pytest.mark.parametrize("changes", [
    [0, 0], [9], [1, 1, 1], [3, -3], [3, -2, 6, 0, -1], [-3, 5, 5, -1, -1],
    [499, -2, 1, 1], [5, 5, 0, 5, 3, -1, 5],
])
def test_exchange_matches_exhaustive_signs(changes):
    outcomes = [
        sum(x * y for x, y in zip(changes, signs, strict=True))
        for signs in product((-1, 1), repeat=len(changes))
    ]
    tail = sum(abs(o) >= abs(sum(changes)) for o in outcomes)
    assert exchange(changes) == Fraction(tail, len(outcomes))
    assert exchange([-x for x in changes]) == exchange(changes)


def test_multiple_comparisons():
    assert holm([0.4, 0.25, 0.001, 0.7]) == [0.8, 0.75, 0.004, 0.8]
    assert holm([0.9, 0.9, 1.0]) == [1, 1, 1]
    assert holm([Fraction(1, 32), Fraction(1, 32)]) == [Fraction(1, 16)] * 2
    for invalid in ([], [-1], [0.1, float("nan")], [1.2]):
        with pytest.raises(ValueError):
            holm(invalid)


def test_cluster_before_exchanging_and_keep_limits():
    rows = [
        dict(sample_id=k, group_id=g, gt="ab")
        for k, g in zip("abcd", "xxyz", strict=True)
    ]
    old = {k: dict(pred=v, at_limit=k == "c") for k, v in zip("abcd", ["", "ab", "abc", "b"])}
    new = {k: dict(pred=v) for k, v in zip("abcd", ["ab", "", "ab", "ab"])}
    stats = block_gain(rows, old, new)
    assert stats["chars"] == 8 and stats["n"] == 4 and stats["groups"] == 3
    assert stats["ties"] == 1 and stats["wins"] == 2 and stats["losses"] == 0
    assert stats["before"] == 4 and stats["after"] == 2
    assert stats["gain"] == 0.25 and stats["saved_without_best"] == 1
    assert stats["probability"] == Fraction(1, 2)
    with pytest.raises(ValueError):
        block_gain(rows + rows, old, new)
    with pytest.raises(ValueError):
        block_gain(rows, old, {"a": new["a"]})

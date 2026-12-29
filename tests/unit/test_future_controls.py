from fractions import Fraction
from itertools import product
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from audit_future_controls import sign_test


@pytest.mark.parametrize("values", [
    (1, 1, 1, 1), (1, 2, 0, -3), (0, 0, 0), (0.125, -0.125, 0.5, -4.0, 1.0, 0.0),
    (Fraction(1, 3), Fraction(2, 5), Fraction(-3, 7), Fraction(2, 3)),
])
def test_exact_including_ties(values):
    extreme = sum(
        abs(sum(s * v for s, v in zip(signs, values, strict=True))) >= abs(sum(values))
        for signs in product([-1, 1], repeat=len(values))
    )
    assert sign_test(values) == Fraction(extreme, 2 ** len(values))


def test_complete_group_count_and_tail():
    with pytest.raises(ValueError, match="24"):
        sign_test([1] * 25)
    assert sign_test([1] * 24) == Fraction(2, 2**24)

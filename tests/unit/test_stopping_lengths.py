from collections import Counter
from fractions import Fraction
from itertools import permutations, product
from pathlib import Path
import sys

import pytest

from ocr_mech.metrics.stopping_lengths import allocations, matched

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import audit_stopping_lengths as audit


def brute(cap, lengths):
    options = [a for a in permutations(lengths)
               if all(i <= j for i, j in zip(a, cap, strict=True))]
    if not options:
        return None, 0
    return [{k: Fraction(v, len(options)) for k, v in Counter(s).items()}
            for s in zip(*options, strict=True)], len(options)


def test_exact_assignment_probabilities_match_every_small_permutation():
    for cap in product(range(3), repeat=3):
        for lengths in product(range(3), repeat=3):
            p, choices = brute(cap, lengths)
            if choices:
                assert allocations(cap, lengths) == (p, choices)
            else:
                with pytest.raises(ValueError):
                    allocations(cap, lengths)


def test_histogram_keeps_trimmed_rows_and_incompatible_prefixes_fixed():
    cap = [3, 5, 9, 9, 6, 0]
    ends = [3, 4, 5, 4, 2, 0]
    fixed = [False, False, False, False, True, False]
    result = matched(cap, ends, trimmed=True, fixed=fixed)
    assert result[0] == {3: 1} and result[4] == {2: 1} and result[5] == {0: 1}
    assert result[1] == {4: 1}
    assert result[2] == result[3] == {4: Fraction(1, 2), 5: Fraction(1, 2)}
    with pytest.raises(ValueError):
        matched([1], [2])
    with pytest.raises(ValueError):
        matched([1], [-1])
    with pytest.raises(ValueError):
        matched([1], [0], fixed=[])


def test_free_cut_never_extends_and_conditional_gain_has_the_right_sign():
    def node(s):
        return dict(pred=s, ids=list(s))
    samples = [dict(before=node(a), after=node(b), isolated=node(c), gt=b, group=k)
               for k, a, b, c in [("g", "甲乙丙", "甲", "丁戊己庚"), ("h", "子丑寅", "子丑", "辰")]]
    for unit in ("ids", "pred"):
        trial = audit.ablations(samples, unit, "".join)
        result = audit.diagnostic(trial)
        assert result["free_edits"] == 3 and result["sync_edits"] == 0
        assert result["gain"] == 1 and result["low"] > 0
        assert result["free_cut"] == 1 and result["refused_extension"] == 1
        matched_out = audit.control(trial, "".join, True)
        assert matched_out["movable"] == 2
        assert matched_out["expected_edits"] == 1
        assert matched_out["expected_size"] == 3
        assert matched_out["expected_cut"] == 2


def test_no_history_or_label_can_affect_the_matched_probabilities():
    a = matched([4, 6, 2], [4, 3, 1])
    b = matched([2, 6, 4], [1, 3, 4])
    assert a == b[::-1]
    assert a[2] == {1: 1}
    assert matched([], []) == []

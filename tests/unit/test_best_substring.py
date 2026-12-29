from itertools import product

import pytest

from ocr_mech.metrics.behavior import distance
from ocr_mech.metrics.best_substring import Distances, distances, summarize


def test_boundary_dynamic_program_matches_enumeration_and_is_reversible():
    words = ["".join(items) for n in range(4) for items in product(("甲", "\n", "1"), repeat=n)]
    for gt, read in product(words[1:], words):
        cuts = range(len(read) + 1)
        v = distances(gt, read)
        assert v == Distances(
            distance(gt, read),
            min(distance(gt, read[i:]) for i in cuts),
            min(distance(gt, read[:i]) for i in cuts),
            min(distance(gt, read[i:j]) for i in cuts for j in cuts if i <= j),
        )
        assert v.left + v.right == v.full - v.substring
        assert v.left == distances(gt[::-1], read[::-1]).right


def test_no_skipping_interior_spaces_or_normalizing_punctuation():
    assert distances("字，", "左字，右右") == Distances(3, 2, 1, 0)
    assert distances("字，", "字,").substring == 1
    assert distances("甲乙", "前甲 乙后").substring == 1
    assert distances("词", "") == Distances(1, 1, 1, 1)
    with pytest.raises(ValueError):
        distances("", "词")


def test_physical_cuts_and_new_recognition_are_distinguished_on_the_same_rows():
    rows = [dict(sample_id=i, group_id=i // 2, gt="甲乙") for i in range(4)]
    base = {i: dict(pred=s) for i, s in enumerate(["上甲乙下", "丙丁", "甲乙", "丙乙"])}
    method = {i: dict(pred=s) for i, s in enumerate(["甲乙", "甲乙", "甲己", "丙乙"])}
    stats = summarize(rows, base, method)
    assert stats["saved"] == 3 and stats["gross_saved"] == 4
    assert stats["residual_saved"] == 1 and stats["residual_gain"] == 1 / 8
    assert stats["head_saved"] == stats["tail_saved"] == 1
    assert stats["beyond_edits"] == 2 and stats["beyond"] == 1
    assert stats["literal_trim"] == stats["exact_in_raw"] == stats["new_exact"] == 1
    assert stats["rescued"] == 2 and stats["harmed"] == 1
    assert stats["low"] < 0 < stats["high"]
    with pytest.raises(ValueError):
        summarize(rows + [rows[0]], base, method)
    with pytest.raises(ValueError):
        summarize(rows, base, {})

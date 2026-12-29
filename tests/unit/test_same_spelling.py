from itertools import product
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import audit_same_spelling as audit


def test_nonself_rate_matches_all_distinct_reading_pairs():
    for n in range(2, 5):
        for data in product(list(product([False, True], repeat=2)), repeat=n):
            pairs = [(a, b) for i, (a, _) in enumerate(data)
                     for j, (_, b) in enumerate(data) if i != j]
            r = audit.match(data)
            assert r["different"] == sum(a and b for a, b in pairs) / len(pairs)
            assert sum(a for a, _ in pairs) == r["vlm"] * (n - 1)
            assert sum(b for _, b in pairs) == r["pp6"] * (n - 1)
    with pytest.raises(ValueError):
        audit.match([(1, 1)])


def test_lexical_and_ink_controls_use_preselected_order_and_distinct_pages():
    def case(key, word, group, far):
        return dict(stamp=key, gt=word, group=group, geometry=dict(removed=2, far_removed=far))

    rows = [case("b", "word", 1, 1), case("a", "word", 1, 2), case("c", "word", 2, 1),
            case("d", "working", 1, 3), case("e", "very", 1, 3)]
    selected, pairs = audit.select(rows)
    assert selected["distinct"] == [rows[1]]
    assert selected["far_more"] == [rows[1], rows[3]]
    assert pairs == [[rows[1], rows[2]]]


def test_spelling_weights_do_not_count_enumerated_pairs_as_observations():
    a = {"raw": dict(pp6=True, vlm=True)}
    b = {"raw": dict(pp6=False, vlm=False)}
    x = audit.repeated_pairs([[a, b], [b, b, b]], "raw")
    assert x["n"] == 5 and x["words"] == 2 and x["greater"] == 1
    assert x["same"] == .25 and x["per_crop_same"] == .2 and x["different"] == 0
    with pytest.raises(ValueError):
        audit.repeated_pairs([], "raw")

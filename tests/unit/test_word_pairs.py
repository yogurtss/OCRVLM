"""Joint reading is stricter than the average of the two directions."""

import pytest

from ocr_mech.metrics.word_pairs import pair_table


def example_rows():
    return [
        dict(meta={"pair": pair}, kind=side, group_id=group, gt=a, alternative=b)
        for pair, group in enumerate(("a", "a", "b", "c"))
        for side, a, b in (("changed", "cqt", "cat"), ("regular", "cat", "cqt"))
    ]


def entry(x, y):
    keys = "raw single_vote ctc_single reverse gap spaced padded".split()
    entries = dict.fromkeys(keys, x)
    entries["parts"] = y
    return dict(candidates=entries, readings={"raw": {"pred": x}}, checks={})


def test_joint_and_insensitive():
    rows = example_rows()
    values = ["cqt", "cat", "cat", "cat", "cqt", "cqt", "cat", "cqt"]
    items = [entry(a, r["gt"]) for r, a in zip(rows, values, strict=True)]
    scores = {x["method"]: x for x in pair_table(rows, items)}
    raw = scores["raw"]
    assert raw["both_exact"] == raw["reversed"] == 1
    assert raw["insensitive"] == 2
    assert raw["changed_exact"] == raw["regular_exact"] == 2
    assert raw["both_regular"] == raw["both_changed"] == 1
    assert scores["parts"]["rescued"] == 3
    assert scores["parts"]["groups"] == 3
    assert scores["parts"]["delta"] == 0.75


def test_pairs_must_be_complete():
    rows = example_rows()
    items = [entry("cqt", "cat")] * len(rows)
    with pytest.raises(ValueError, match="Missing counterpart"):
        list(pair_table(rows[:-1], items[:-1]))
    rows[1]["group_id"] = "elsewhere"
    with pytest.raises(ValueError, match="Incompatible"):
        list(pair_table(rows, items))

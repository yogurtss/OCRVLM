from types import SimpleNamespace

import pytest

from ocr_mech.experiments.cec_mini import calibration, propose, select
from ocr_mech.interventions.context import matched_pairs


def test_offsets_use_paired_dev_only():
    group = dict(sha256="abc", rows=[], values=[])
    for h in (0, 1):
        for x in (0, 1):
            for family, split in [(0, "dev"), (4, "transfer")]:
                group["rows"].append(dict(split=split, family=family, x=x, c=h,
                                          group=str(family), kind="rowspan"))
                group["values"].append(dict(full=[family+2*x, family+2*x+7]))
    assert calibration([group], "abc") == {"rowspan": [1, 8]}
    with pytest.raises(ValueError, match="checkpoints"):
        calibration([group], "other")
    group["rows"].pop(0)
    group["values"].pop(0)
    with pytest.raises(ValueError, match="Unpaired"):
        calibration([group], "abc")


def test_eligibility_and_fallback():
    model = SimpleNamespace(encode=list)
    assert propose(model, "text", "无重复内容") is None
    assert propose(model, "text", "环境保护，环境保户")[:2] == ("ocr", 0)
    assert propose(model, "formula", "x_{i1}+x_{i_{2}}")[:2] == ("nested", 0)
    assert propose(model, "formula", "a+b") is None
    assert select({}, "x") == ["x"] * 3
    assert select(dict(choices=["a", "b"], m=1, centers=[0, 1, 2]), "b") == ["b", "b", "a"]


def test_same_column_events_use_original_history():
    tags = dict(ecel=1, ucel=2, fcel=3, lcel=4, nl=5)
    ids = [3, 1, 5, 3, 3, 5, 3, 2, 5, 3, 3, 5, 3, 1]
    assert list(matched_pairs(ids, tags)) == [(1, 7, (1, 2)), (7, 13, (1, 2))]

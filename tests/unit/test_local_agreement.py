import math

import pytest

from ocr_mech.interventions.local_agreement import METHODS, Trial, choices


def example(**kwargs):
    x = Trial("乙", -2.0, -2.0, -0.5, 5.0, 0.0, 1.0, 0.0, -5.0, 5.0)
    return x._replace(**kwargs)


def test_one_proposal_per_line_and_ties_keep_first():
    assert set(choices("甲", [])) == set(METHODS)
    assert set(choices("甲", []).values()) == {"甲"}
    pred = choices("甲", [example(), example(pred="丙")])
    assert pred["cover"] == pred["first"] == pred["full"] == "甲"
    assert pred["strict"] == pred["no_render"] == "乙"
    assert choices("甲", [example(cover=None)])["strict"] == "甲"


def test_excluding_both_render_terms_can_change_the_winner():
    separated = example(letter_a=-2, letter_b=2)
    d = choices("甲", [separated])
    assert d["strict"] == d["no_midpoint"] == "甲"
    assert d["no_render"] == d["no_separation"] == "乙"
    biased = example(letter_a=2, letter_b=10)
    d = choices("甲", [biased])
    assert d["strict"] == d["no_separation"] == "甲"
    assert d["no_render"] == d["no_midpoint"] == "乙"


@pytest.mark.parametrize("key,value,relaxed", [
    ("far", 3.0, "no_far"), ("blank", 3.0, "no_blank"), ("shift_drop", -1e-6, "no_shift"),
])
def test_conjunctive_controls(key, value, relaxed):
    d = choices("甲", [example(**{key: value})])
    assert d["strict"] == d["no_render"] == "甲"
    assert d[relaxed] == "乙"


def test_previous_thresholds_and_clipping():
    assert choices("甲", [example(cover=-4, near=16)])["strict"] == "甲"
    values = example(cover=0, near=2.5, blank=0, letter_a=-3, letter_b=3).evaluate()
    assert values["strict"] == 1.5
    assert values["strict"] > math.log(4)


def test_bad_scores_or_duplicate_proposals_are_rejected():
    with pytest.raises(ValueError):
        choices("甲", [example(near=float("inf"))])
    with pytest.raises(ValueError):
        choices("甲", [example(), example()])

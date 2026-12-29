import pytest

from ocr_mech.metrics import group_transfer as study


def cell(n):
    data = [0, 0, 1, n+1, -1, -3, 3, 1+n]
    return [dict(logit=data, choice=[0]*8, mass=[.8]*8)]*2


def test_selection_does_not_cross_layer_or_target():
    names = {"003.000": (3, 0), "003.001": (3, 1), "006.000": (6, 0)}
    result = study.treatments(names, "003.001")
    assert result["selected"] == (0, {(3, 1)})
    assert result["next"] == (1, {(3, 1)})
    assert result["sibling"] == (0, {(3, 0)})
    assert result["without"] == (0, {(3, 0), (6, 0)})
    assert result["all"][1] == set(names.values())
    with pytest.raises(ValueError):
        study.treatments(names, "006.000")


def test_same_layer_time_and_remainder_controls():
    values = dict(selected=cell(5), sibling=cell(3), next=cell(-2), all=cell(10), without=cell(9))
    terms = study.effects(values)
    assert terms["logit_selected"] == 5
    assert terms["logit_over_sibling"] == 2
    assert terms["logit_over_next"] == 7
    assert terms["logit_contribution"] == 1
    assert terms["choice_contribution"] == terms["mass_contribution"] == 0


def test_average_four_cases_then_both_fonts_and_require_all_groups():
    def image(n):
        return {h: {k: cell(n+i) for k in study.SITES} for i, h in enumerate(study.CASES)}
    obs = [(2, 0, image(1)), (5, 0, image(5)), (7, 1, image(0)), (8, 1, image(2))]
    rows, stats = study.summary(obs, "x", "type", "001.000", [0, 1], 1234)
    assert len(rows) == 4 and len(stats) == 24
    term = next(v for v in stats if v["term"] == "logit_selected")
    assert term["mean"] == pytest.approx(3.5)
    assert term["n"] == 2
    assert sum(v["primary"] for v in stats) == 4
    with pytest.raises(ValueError):
        study.summary(obs[:-1], "x", "type", "001.000", [0, 1], 1234)
    with pytest.raises(ValueError):
        study.adjust(stats, ["x"])

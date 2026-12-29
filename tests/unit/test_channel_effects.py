import numpy as np
import pytest

from ocr_mech.metrics import channel_effects as ce


def test_field_and_complement_leave_channel_sums_alone():
    rng = np.random.default_rng(812)
    base = rng.integers(0, 256, size=(12, 13, 3), dtype=np.uint8)
    source = base.copy()
    positions = ((1, 2), (7, 8))
    views = dict(ce.prepare(base, positions, (4, 3)))
    assert np.array_equal(base, source) and np.array_equal(views["rgb"], base)
    assert set(views) == set(ce.VIEWS)
    for altered in views.values():
        assert np.array_equal(base.sum(-1), altered.sum(-1))
    mask = np.zeros(base.shape[:2], dtype=bool)
    mask[2:5, 1:5] = mask[8:11, 7:11] = True
    for name, region in [("words", mask), ("context", ~mask)]:
        assert np.array_equal(views[name][~region], base[~region])
        assert np.array_equal(views[name][region], views["reverse"][region])
    for xy in [((1, 2), (2, 3)), ((-1, 0), (7, 8)), ((0, 0),), ((1, 2), (12, 1))]:
        with pytest.raises(ValueError):
            dict(ce.prepare(base, xy, (4, 3)))


def linear(first, second, distant, written, bias):
    out = {}
    for case in ce.CASES:
        a, b = (0.5 if k == "X" else -0.5 for k in case)
        early = bias + first*a + distant*b
        late = bias + second*b + distant*a
        out[case] = dict(first=early, second={"X": late+written/2, "O": late-written/2}, grid=[1, 2, 3])
    return out


def test_bias_and_other_position_do_not_enter_own_effect():
    details = ce.effects(linear(6, 14, 2, 4, -1))
    assert details == dict(own=10., first=6., second=14., other=2., written=4., center=-1., classified=1.)
    assert ce.effects(linear(0, 0, 0, 0, 0))["classified"] == 0.
    assert ce.effects(linear(0, 0, 0, 0, 10))["classified"] == 0.5


def test_summaries_are_paired_by_page_with_one_family():
    original = linear(6, 14, 2, 4, -1)
    missing = linear(2, 6, 2, 0, 0)
    page = {k: {v: (original if v == "rgb" else missing)[k] for v in ce.VIEWS} for k in ce.CASES}
    rows = list(ce.summarize("a", [page]*10, 7))
    by_view = {r["view"]: r for r in ce.adjust(rows, ["a"]) if r["primary"]}
    assert len(by_view) == 5
    for row in by_view.values():
        assert row["mean"] == row["ci_low"] == row["ci_high"] == 6.
        assert row["positive"] == row["n"] == 10 and row["p_holm"] == 5/512
    with pytest.raises(ValueError):
        ce.adjust(rows, ["a", "b"])
    page["XO"]["rgb"]["grid"] = [1, 1, 3]
    with pytest.raises(ValueError):
        list(ce.pages([page]))
    with pytest.raises(ValueError):
        ce.effects({"XX": original["XX"]})
    original["XX"]["first"] = float("nan")
    with pytest.raises(ValueError):
        ce.effects(original)

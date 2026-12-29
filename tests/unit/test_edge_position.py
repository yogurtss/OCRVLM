import numpy as np
import pytest
from PIL import Image, ImageDraw

from ocr_mech.data.edge_position import VISIBLE, cross_position
from ocr_mech.interventions.center_strip import center_band, shortening_or_retry
from ocr_mech.metrics.edge_position import direction
from ocr_mech.metrics.evidence import center_controls
from ocr_mech.metrics.mini_cases import anomaly_count, evaluate_cases


def artificial():
    im = Image.new("RGB", (780, 100), "white")
    draw = ImageDraw.Draw(im)
    for x in range(10, 751, 48):
        draw.rectangle((x, 34, x + 18, 64), fill="black")
        draw.rectangle((x + 18, 56, x + 37, 64), fill="black")
    return im


def test_opposite_sides_contain_bitwise_identical_donor_ink_and_the_same_center():
    target, donor = artificial(), artificial()
    orig, top_a, bottom_a, top_b, bottom_b = map(np.array, cross_position(target, donor))
    for left, right in ((top_a, bottom_a), (top_b, bottom_b)):
        np.testing.assert_array_equal(left[:VISIBLE], right[-VISIBLE:])
        np.testing.assert_array_equal(left[VISIBLE:], orig[VISIBLE:])
        np.testing.assert_array_equal(right[:-VISIBLE], orig[:-VISIBLE])
    assert not np.array_equal(top_a, top_b)


def test_two_cuts_are_paired_before_comparing_sides():
    trials = {
        "above_head": dict(start=-4, end=4),
        "above_tail": dict(start=-2, end=0),
        "below_head": dict(start=2, end=-1),
        "below_tail": dict(start=4, end=-1),
    }
    assert direction(trials, "start") == 6
    assert direction(trials, "end") == 3


def test_geometry_rejects_two_intact_lines_and_preserves_original_center_pixels():
    im = artificial()
    assert center_band(im)[0] is None
    ImageDraw.Draw(im).rectangle((1, 90, 764, 99), fill="black")
    band, reason = center_band(im)
    assert band is not None and not reason
    masked = np.array(band.isolate(im))
    np.testing.assert_array_equal(masked[34:65], np.array(im)[34:65])
    assert masked[-2].min() == 255
    two = Image.new("RGB", im.size, "white")
    draw = ImageDraw.Draw(two)
    for y in (15, 65):
        draw.rectangle((10, y, 749, y + 15), fill="black")
    assert center_band(two)[0] is None
    assert center_band(Image.new("L", (80, 20), 0))[0] is None


def test_only_a_bounded_complete_line_can_recover_a_runaway_output():
    runaway = "丙" * 500
    assert shortening_or_retry(runaway, "甲乙丙丁", True)
    for text in ("甲乙", "甲乙丙丁\n乙", "甲乙丙丁�", "丙" * 200):
        assert not shortening_or_retry(runaway, text, True)
    assert not shortening_or_retry(runaway, "甲乙丙丁", False)
    systems = dict(
        baseline={"a": dict(pred=runaway, at_limit=True)},
        ctc_only={"a": dict(pred="甲乙丙丁")},
        checked_fields={"a": dict(pred="另一个读法")},
    )
    audit = {"a": dict(pred="甲乙丙丁", masked="甲乙丙丁", horizontal="戊己庚辛")}
    report = center_controls(systems, audit)
    assert report["center_limit"]["a"]["pred"] == "甲乙丙丁"
    assert report["center_checked"]["a"]["pred"] == "甲乙丙丁"
    assert report["horizontal_length"]["a"]["pred"] == "戊己庚辛"
    with pytest.raises(ValueError, match="Wrong center trace"):
        center_controls(systems, {"a": dict(pred="错误")})


def test_chaos_only_scores_known_words_and_exposes_ambiguous_hits():
    row = dict(
        sample_id="a",
        group_id="x",
        source="chaos_bench_block",
        task="text",
        gt="",
        spans=[dict(visible="speling", prior="spelling"), dict(visible="Exat", prior="Exact")],
    )
    pred = "spelling and speling Exact"
    assert anomaly_count(row, pred) == (1, 2, 1, 1)
    metrics, quality, groups = evaluate_cases([row], {"a": dict(pred=pred)})
    assert metrics["visible_rate"] == 0.5
    assert quality == [0.5] and groups == [("x", 1, 2)]
    assert anomaly_count(row, "exat") == (0, 2, 0, 0)

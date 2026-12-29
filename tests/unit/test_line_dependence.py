import numpy as np
import pytest

from ocr_mech.metrics.line_dependence import evaluate_lines, shared_phrases, tails, uncertainty


def test_shared_phrases_uses_transitive_closure_without_grouping_short_segments():
    refs = ["abab", "ＢＢ.Ｃ!", "下雨天", "ab-BCx", "雨", "雨", "晚下雨"]
    assert shared_phrases(refs, 2) == [0, 0, 2, 0, 4, 5, 2]
    assert shared_phrases(["b", "b"], 8) == [0, 1]
    with pytest.raises(ValueError):
        shared_phrases(refs, 0)


def test_ratios_keep_paired_denominators_and_do_not_discard_saturated_rows():
    results = uncertainty(
        ["one", "two", "two"],
        [0, 0, 1],
        [3, 1, 2],
        [[3, -6], [1, -2], [2, -4]],
        draws=320,
    )
    assert results[0]["block_low"] == results[0]["block_high"] == 1.0
    assert results[1]["phrase_low"] == results[1]["crossed_high"] == -2.0
    assert 0 < results[1]["crossed_draws"] < 320
    assert results[1]["phrase_draws"] == results[1]["block_draws"] == 320


def test_trim_pair_symmetric_and_zero_sensitivity():
    sizes, before, after = [2, 4, 5], [98, 1, 0], [0, 1, 5]
    out = tails(sizes, before, after)
    assert out["gain"] == 93 / 11 and out["limited"] == -3 / 11
    assert out["trim"] == -5 / 9 and out["trim_n"] == 1
    assert out["trim"] == -tails(sizes, after, before)["trim"]
    assert out["best_line"] == 98 and out["worst_line"] == -5
    assert out["wins"] == out["rescued"] == out["losses"] == out["harmed"] == 1
    assert tails([1], [3], [0])["trim_n"] == 0
    with pytest.raises(ValueError):
        tails([1], [], [0])


def test_leave_one_group_recomputes_corpus_denominator():
    rows = [
        dict(sample_id=1, group_id="x", gt="ABCDEFGH"),
        dict(sample_id=2, group_id="y", gt="ABCDEFGH"),
        dict(sample_id=3, group_id="z", gt="0123456789"),
    ]
    old = {1: {"pred": ""}, 2: {"pred": "ABCD1234"}, 3: {"pred": rows[2]["gt"]}}
    new = {r["sample_id"]: {"pred": r["gt"]} for r in rows}
    new[3]["pred"] += "+"
    (row,) = evaluate_lines(rows, {"a": old, "b": new}, [("a", "b")], draws=313)
    assert row["block_min_leave_one"] == pytest.approx(3 / 18)
    assert row["phrase_min_leave_one"] == pytest.approx(-1 / 10)
    assert row["gain"] == pytest.approx(11 / 26)
    assert row["phrase_best"] == 12 and row["blocks"] == 3 and row["phrases"] == 2
    with pytest.raises(ValueError):
        list(evaluate_lines(rows + [rows[0]], {"a": old, "b": new}, [("a", "b")]))
    with pytest.raises(ValueError):
        uncertainty([1], [1], [5], np.array([1]))

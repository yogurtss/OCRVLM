from collections import Counter, defaultdict

import numpy as np
import pytest
from PIL import Image

from ocr_mech.data.classical_flow import attenuate
from ocr_mech.data.classical_insert import variants
from ocr_mech.interventions import glyph_doubles
from ocr_mech.interventions.line_canvas import keep_rows
from ocr_mech.metrics import classical_diagnostics as checks
from ocr_mech.metrics.classical_rates import text_rates
from ocr_mech.report.classical_accuracy import rates
from ocr_mech.report.classical_summary import merge


def test_accuracy_pools_denominators_and_separates_character_and_page_scores():
    a = {"pages": "1", "chars": "20", "errors": "1", "exact": "0", "fixed": "0", "spoiled": "1"}
    b = {"pages": "3", "chars": "180", "errors": "0", "exact": "3", "fixed": "1", "spoiled": "0"}
    scores = rates([a, b])
    assert scores["n"] == 4 and scores["exact_pct"] == 75
    assert scores["character_pct"] == pytest.approx(99.5)
    assert scores["fixed"] == scores["spoiled"] == 1
    assert rates([dict(a, lines="2", exact="1")])["exact_pct"] == 50
    with pytest.raises(ValueError):
        rates([])


def test_cer_wer_and_mean_normalized_edit_use_different_denominators():
    pytest.importorskip("rapidfuzz")
    stats = text_rates([("a  b", "a\nc", "en"), ("甲乙", "甲", "zh"), ("a", "ab", "en")])
    assert stats["errors"] == 3 and stats["chars"] == 6 and stats["cer"] == 0.5
    assert stats["words"] == 3 and stats["wer"] == pytest.approx(2 / 3)
    assert stats["ned"] == pytest.approx((1 / 3 + 1 / 2 + 1 / 2) / 3)
    assert stats["insert"] == stats["delete"] == stats["replace"] == 1
    assert text_rates([("汉字", "", "zh")])["wer"] is None
    with pytest.raises(ValueError):
        text_rates([("", "missing reference", "en")])


def test_font_errors_distinguish_false_candidates_from_spoiled_pages():
    a = {"old": "still", "new": "stilt", "start": 0}
    b = {"old": "teapot", "new": "teappot", "start": 6}
    source = "still teapot"
    out = {"pred": "stilt teappot", "edits": [a, b]}
    counts = checks.font_effects(source, "still teappot", [a, b], out)
    assert counts["lt"] == counts["lt_accepted"] == counts["lt_harmful"] == 1
    assert counts["before"] == counts["errors"] == counts["helpful"] == counts["harmful"] == 1
    assert counts["spoiled"] == counts["worse"] == 0
    keep = checks.font_effects(source, source, [a], {"pred": source, "edits": []})
    assert keep["lt_harmful"] == 1 and keep["lt_accepted"] == 0
    assert checks.font_effects(source, source, [], {"pred": source, "edits": []})["lt"] == 0


def test_new_character_and_repeat_have_the_same_insertion_point():
    assert variants("teapot", 4, "r") == {
        "normal": "teapot",
        "repeat": "teappot",
        "other": "teaprot",
    }
    with pytest.raises(ValueError):
        variants("teapot", 4, "o")
    with pytest.raises(ValueError):
        variants("book", 2, "i")


def test_doubles_require_better_width_without_replicating_punctuation():
    assert not list(glyph_doubles.longer("apple.", 6.4, len))
    assert list(glyph_doubles.longer("apple.", 6.8, len)) == [
        "aapple.",
        "appple.",
        "applle.",
        "applee.",
    ]


def test_omissions_include_missing_anchors_and_filtered_candidates():
    row = {"mode": "XX", "anchors": [["one", "is"], ["our", "is"]], "targets": ["boatt", "boatt"]}
    texts = {"native": "one boat is blue", "guided": "one boat is blue"}
    option = {"new": "boatt", "ink": 0.6}
    observations = {"words": [{"start": 4, "options": [option]}]}
    assert list(checks.omissions(row, texts, observations)) == ["filtered", "not_one_edit"]


def test_projection_keeps_row_pixels_and_native_coordinates():
    data = np.full((60, 90, 3), 255, np.uint8)
    for y in (6, 31):
        data[y : y + 10, 10:80] = [10, 40, 80]
    image = Image.fromarray(data)
    layers = list(keep_rows(image))
    assert len(layers) == 2
    for i, layer in enumerate(layers):
        assert layer.size == image.size
        expected = data.copy()
        other = (31, 6)[i]
        expected[other : other + 10] = 255
        assert np.array_equal(np.asarray(layer), expected)
    assert np.array_equal(np.asarray(image), data)
    assert not list(keep_rows(Image.new("RGB", (90, 60), "white")))


def test_attenuation_is_deterministic_and_paired():
    image = Image.new("L", (90, 60), 200)
    assert attenuate(image, 10).tobytes() == attenuate(image, 10).tobytes()
    assert attenuate(image, 10).tobytes() != attenuate(image, 20).tobytes()


def test_exchange_requires_both_locations_not_presence():
    rows, data = [], {}
    for mode in ("OO", "OX", "XO", "XX"):
        words = ["boat" if c == "O" else "boatt" for c in mode]
        rows.append(
            {
                "mode": mode,
                "sample_id": mode,
                "face": "A",
                "group_id": "q",
                "color": True,
                "targets": words,
                "anchors": [["one", "floats"], ["my", "sails"]],
            }
        )

        def text(a, b):
            return f"one {a} floats and my {b} sails"

        data[mode] = {"correct": text(*words), "swapped": text(*reversed(words))}
    good, bad = list(checks.location_pairs(rows, data, "reader"))
    assert good["all_four"] == good["crossed"] == 1
    assert bad["crossed"] == bad["all_four"] == 0
    with pytest.raises(ValueError):
        list(checks.location_pairs(rows[:-1], data, "reader"))


def test_edit_effect_uses_whole_string_and_keeps_neutral_edits():
    tally = defaultdict(Counter)
    edit = {
        "start": 1,
        "old": "a",
        "new": "b",
        "action": "replace",
        "gain": 0.1,
        "cost": 0.1,
        "beta": 1.0,
    }
    scores = {"lengths": [1, 2], "ranks": [1, 2], "native": -3.0, "blank": -8.0, "away": -3.0}
    for gt in ("ca", "cb", "cc"):
        checks.account(tally, "ca", gt, edit, scores, False)
    assert tally["longer", "guided"] == tally["all", "pool"]
    assert tally["all", "pool"]["neutral"] == tally["all", "pool"]["helpful"] == 1
    assert tally["all", "lm"]["missed"] == 1


def test_merged_reports_reject_conflicting_counts():
    row = {"model": "p", "split": "transfer", "subset": "printed", "method": "native", "errors": 3}
    assert merge([[row], [dict(row, exact=8)]]) == [dict(row, exact=8)]
    with pytest.raises(ValueError):
        merge([[row], [dict(row, errors=4)]])

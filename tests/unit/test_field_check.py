from types import SimpleNamespace

import pytest

from ocr_mech.interventions import field_check as fields
from ocr_mech.metrics.evidence import grid_controls


def test_number_veto_retains_an_independent_letter_change():
    row = dict(
        selected=3,
        pred="明月日",
        line_read="明月日",
        regions=[(0, 1, 0, 1), (1, 3, 1, 2)],
        cover_edges=[
            dict(position=0, full=-2.3),
            dict(position=1, full=-0.5),
            dict(position=1, full=-0.1, sum=-2.5),
        ],
        scores=[1, 2, 3, 4],
    )
    assert fields.decimal_changes("名19日", row, 1.4) == ("明19日", 1)
    assert fields.decimal_changes("名19日", row, 2.6) == ("明月日", 0)
    with pytest.raises(ValueError, match="lattice"):
        fields.decimal_changes("名19日", dict(row, pred="抄错"), 1.4)


def test_width_changes_only_matching_punctuation():
    assert fields.pair_widths("A乙，甲?", "Ａ己,甲？") == ("A乙,甲？", "Ａ己，甲?", 2)
    assert fields.pair_widths("A,B", "A！B") == ("A,B", "A！B", 0)
    assert fields.pair_widths("甲", None) == ("甲", None, 0)
    # Two duplicate target commas have no unique assignment.
    assert fields.pair_widths("甲,乙", "甲，，乙")[2] == 0


def test_width_requires_two_supported_contexts_and_abstains_on_reader_drift(monkeypatch):
    row = dict(pred="甲,乙", line_read="甲，丙")
    ctc = SimpleNamespace(alphabet={}, read=lambda _: ("甲，丙", None))
    costs = {"甲,乙": -10, "甲，乙": -1, "甲，丙": -1, "甲,丙": -2}
    monkeypatch.setattr(fields, "path_log_probs", lambda *a: costs)

    def decide():
        return fields.check_fields(ctc, None, "甲,乙", row, margin=1.4, width_margin=7)

    assert decide()[0] == "甲,乙"
    costs["甲,丙"] = -9
    assert decide()[0] == "甲，乙"
    costs["甲,丙"] = None
    assert decide()[1]["reason"] == "unsupported_width"
    ctc.read = lambda _: ("读法变了", None)
    assert decide()[1]["reason"] == "auxiliary_drift"


def test_inline_guard_handles_only_flat_arithmetic():
    assert fields.simple_inline(r"测量\(12\times3mm\)。") == "测量12×3mm。"
    for text in (r"\(a_{b}\)", r"\(\timesheet\)", r"\(P\text{abc}\)", r"\(\frac{a}{b}\)"):
        assert fields.simple_inline(text) == text


def test_grid_controls_keep_zero_coverage_and_primary_decisions():
    data = {"x": dict(pred="kept"), "y": dict(pred="before"), "z": dict(pred="orig")}
    calls = {
        "x": dict(pred="kept", grid_attempt=True),
        "y": dict(pred="after", route="caption"),
        "z": dict(pred="orig", grid_attempt=True, preferences=[-0.2, 3.0, -2.0], alternate="alt"),
    }
    controls = grid_controls(data, calls, 1.4)
    assert controls["two_grids"]["z"]["pred"] == "alt"
    assert controls["agreement_only"]["z"]["pred"] == "orig"
    for preds in controls.values():
        assert preds["y"]["pred"] == "after" and preds["x"]["pred"] == "kept"
    calls["z"]["pred"] = "different"
    with pytest.raises(ValueError, match="Inconsistent"):
        grid_controls(data, calls, 1.4)

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from audit_formula_phase import PLACES, outcome


def trial():
    views = {v: dict(pred="x+y", truncated=False) for v in (*PLACES, "pooled")}
    return dict(pred="x+y", phase=dict(views=views))


def test_which_candidate_was_missing():
    row = dict(gt="x+z", meta=dict(alternatives=["z+x"]))
    base = dict(pred="x+z")
    result = trial()
    miss = outcome(row, base, result)
    assert miss["harm_all_missed"] == miss["harm_identical_misses"] == 1
    assert miss["harm_contains_correct"] == 0 and miss["any_with_baseline"] == 1
    result["phase"]["views"]["left"]["pred"] = "z + x"
    mixed = outcome(row, base, result)
    assert mixed["harm_all_missed"] == mixed["harm_identical_misses"] == 0
    assert mixed["harm_contains_correct"] == mixed["harm_center_missed"] == 1
    assert mixed["any_view"] == mixed["mixed"] == mixed["harm_output_seen"] == 1


def test_phase_diagnostic_rejects_missing_or_changed_views():
    record = trial()
    record["pred"] = "x+z"
    with pytest.raises(ValueError, match="reproduce"):
        outcome(dict(gt="x+z"), dict(pred="x+z"), record)
    record["phase"]["views"]["right"]["truncated"] = True
    with pytest.raises(ValueError, match="complete"):
        outcome(dict(gt="x+z"), dict(pred="x+z"), record)

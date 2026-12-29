from fractions import Fraction
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from compare_checked_history import FAMILIES, adjust, matched


def test_history_preserves_tasks_and_missing_regions():
    groups = {"line": [{"sample_id": "1"}, {"sample_id": "2"}], "table": [{"sample_id": "3"}]}
    assert matched(groups, {"1": "", "2": "line"}) == {"line": groups["line"]}
    with pytest.raises(ValueError, match="Partial"):
        matched(groups, {"1": "line", "3": "table"})
    with pytest.raises(ValueError, match="Unknown"):
        matched(groups, {"missing": "text"})


def test_keep_all_historical_ties_in_separate_and_joint_adjustments():
    def families():
        return {k: [{"exact": Fraction(1, 1000)}] + [{"exact": Fraction(1)} for _ in range(v-1)]
                for k, v in FAMILIES.items()}

    results = list(adjust(families()))
    assert len(results) == 81
    significant = [r for r in results if r["p_holm"] < .05]
    assert [r["reference"] for r in significant] == list(FAMILIES)
    assert [r["p_holm"] for r in significant] == [.021, .030, .030]
    assert all(r["p_all"] == .081 for r in significant)
    bad = families()
    bad["previous"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        list(adjust(bad))

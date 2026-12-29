import numpy as np
import pytest
from scipy.stats import binomtest

from ocr_mech.metrics import line_risk as risk


def test_holm_monotone_even_when_later_value_has_smaller_product():
    assert risk.holm([0.9, 0.02, 0.03, 0.01]) == pytest.approx([0.9, 0.06, 0.06, 0.04])
    for bad in ([], [np.nan], [1.2]):
        with pytest.raises(ValueError):
            risk.holm(bad)


def test_zero_observed_losses_still_allow_positive_risk():
    assert risk.upper_loss(0, 0, 1) is None
    assert risk.upper_loss(0, 20, 3) == pytest.approx(1 - (0.05 / 3) ** (1 / 20))
    assert risk.upper_loss(20, 20, 3) == 1
    assert risk.upper_loss(1, 20, 3) > risk.upper_loss(0, 20, 3)


def test_signs_and_exact_losses_are_scored_by_group():
    stats = risk.group_stats(
        np.array([0, 4, 2, 1, 0, 0, 1]), np.array([4, 0, 0, 0, 1, 1, 0]),
        np.array([0, 0, 1, 2, 3, 3, 4]),
    )
    assert stats["wins"] == 4 and stats["losses"] == 3
    assert stats["winning_groups"] == 3 and stats["losing_groups"] == 1
    assert stats["harmed_groups"] == 2 and stats["eligible_groups"] == 2
    assert stats["sign_p"] == binomtest(3, 4).pvalue


def test_cross_model_gains_and_harms_are_not_pooled():
    rows = [dict(sample_id=i, group_id=i, gt="ab") for i in range(3)]

    def preds(seqs):
        return {i: {"pred": text} for i, text in enumerate(seqs)}

    outputs = {
        m: {"old": preds(["a", "ab" if m != "a" else "b", "ab"]),
            "new": preds(["ab", "ab" if m == "a" else "b", "a"])}
        for m in "abc"
    }
    records = list(risk.adjusted(list(risk.evaluate(rows, outputs, [("old", "new")]))))
    assert [v["wins"] for v in records] == [2, 1, 1]
    assert len(records) == 3 and records[0]["family_size"] == 3
    assert records[0]["all_improve"] == records[0]["all_worse"] == 1
    assert records[0]["conflicting"] == 1 and records[0]["any_harm"] == 2
    assert records[0]["all_exact"] == records[0]["all_exact_lost"] == 1
    del outputs["a"]["new"][2]
    with pytest.raises(ValueError, match="Missing"):
        list(risk.evaluate(rows, outputs, [("old", "new")]))

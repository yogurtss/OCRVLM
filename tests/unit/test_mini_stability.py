from fractions import Fraction
from itertools import product
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from score_mini_stability import contrast, grouped_gain


def test_group_deletions_keep_the_original_character_weights_and_cancellations():
    old = [("a", 4, 5), ("a", 1, 5), ("b", 0, 30), ("c", 2, 10)]
    new = [("a", 0, 5), ("a", 2, 5), ("b", 1, 30), ("c", 2, 10)]
    result = grouped_gain(old, new, "cer")
    assert result["gain"] == 2 / 50
    assert (result["sources"], result["positive"], result["negative"], result["tied"]) == (3, 1, 1, 1)
    assert result["min_leave_one_out"] == -1 / 40
    assert result["max_leave_one_out"] == 3 / 20
    assert result["leave_negative"] == 1 and result["leave_positive"] == 2
    assert result["exact"] == 1
    reverse = grouped_gain(old, new, "visible_rate")
    assert reverse["gain"] == -result["gain"]
    assert reverse["min_leave_one_out"] == -result["max_leave_one_out"]


def test_page_scores_remain_equal_weighted_before_merging_sibling_pages():
    groups = ["A.pdf_1", "A.pdf_2", "B", "C", "D", "E"]
    old = [(g, 0.5, 1) for g in groups]
    new = [(g, y, 1) for g, y in zip(groups, (0.6, 0.35, 0.9, 0.8, 0.5, 0.72))]
    report = grouped_gain(old, new, "teds", document=True)
    diffs = [Fraction(x) - Fraction(0.5) for g, x, _ in new]
    d = [diffs[0] + diffs[1], *diffs[2:]]
    p = sum(abs(sum(u * v for u, v in zip(signs, d))) >= abs(sum(d))
            for signs in product([-1, 1], repeat=5))
    assert report["sources"] == 5 and report["denominator"] == 6
    assert report["exact"] == Fraction(p, 32)
    assert report["max_leave_one_out"] == float(sum(d[1:]) / 4)
    assert report["gain"] == float(sum(d) / 6)
    other = grouped_gain(old, new, "text_edit", document=True)
    assert other["gain"] == -report["gain"] and other["exact"] == report["exact"]


def test_small_families_keep_degenerate_outcomes():
    base = [(str(i), 1, 1) for i in range(5)]
    tie = grouped_gain(base, base, "cer")
    assert tie["exact"] == 1 and tie["leave_tied"] == 5
    new = [(g, 0, n) for g, a, n in base]
    issue = grouped_gain(base, new, "formula_edit")
    assert issue["exact"] == Fraction(1, 16)
    assert issue["min_leave_one_out"] == issue["max_leave_one_out"] == 1
    with pytest.raises(ValueError, match="two or more"):
        grouped_gain(base[:1], base[:1], "cer")
    with pytest.raises(ValueError, match="Unpaired"):
        grouped_gain(base, base[::-1], "visible_rate")
    with pytest.raises(ValueError, match="Unpaired"):
        grouped_gain(base, [(g, x, 5) for g, x, n in new], "visible_rate")


def test_stability_reconciles_source_primary_score_and_signed_effect():
    values = {"baseline": {"a": {"pred": "x"}, "b": {"pred": "y"}},
              "revised": {"a": {"pred": "x"}, "b": {"pred": "z"}}}
    cases = [dict(sample_id=g, group_id=g, source="synth_ctrl", task="text", gt=w)
             for g, w in zip("ab", "xz")]
    meta = dict(n="2", groups="2", metric="cer", changed="1", wins="1", losses="0")
    summary = {("ovis", "Synthetic control", "text", k): dict(meta, cer=v, delta=d)
               for k, v, d in [("baseline", "0.5", "0"), ("revised", "0", "-0.5")]}
    result = contrast(cases, values, "ovis", summary, None)
    assert result["gain"] == 0.5 and result["leave_tied"] == 1
    target = summary["ovis", "Synthetic control", "text", "revised"]
    target["delta"] = "0.5"
    with pytest.raises(ValueError, match="recover"):
        contrast(cases, values, "ovis", summary, None)
    target["cer"] = "0.5"
    with pytest.raises(ValueError, match="Disagrees"):
        contrast(cases, values, "ovis", summary, None)

import pytest

from ocr_mech.report.evidence_tables import MODELS
from ocr_mech.report.minisets import comparisons


def _group(line=False):
    metrics = {"baseline": 0.60}
    extra = ("cover_lines", "span_whole", "ctc_only") if line else ("document_fusion",)
    metrics.update({name: 0.64 for name in extra})
    methods = ("spanning_line", "spanning_fields") if line else ("review",)
    metrics.update({k: 0.68 for k in methods})
    rows = []
    for model in MODELS:
        for method, score in metrics.items():
            if not line and model == "ovis" and method == "document_fusion":
                continue
            refs = ["baseline"]
            if method in methods and (line or model != "ovis"):
                refs.extend(extra)
            if method == "spanning_fields":
                refs.append("spanning_line")
            for ref in refs:
                change = round(score - metrics[ref], 3)
                row = dict(
                    cohort="grid_check" if line else "hme_dev", dataset="source", protocol="dataset",
                    model=model, metric="hit_rate", task="text" if line else "formula",
                    reference=ref, method=method, hit_rate=str(score), changed="3",
                    n="441" if line else "25", groups="25", wins="3", losses="0",
                    rescued="0", harmed="0", base_perfect="14", perfect="14",
                    ci_low="-0.01", ci_high="0.10", delta=str(change),
                )
                if line and method in methods:
                    row.update(direct="1", direct_differences="0", masked_before="2", grid_veto="0")
                elif not line:
                    row.update(scope="formula", policy="document_guard")
                rows.append(row)
    return rows


def test_minisets_use_the_paired_interval_against_previous_readings():
    result = comparisons(_group() + _group(True), complete=False)
    assert len(result) == 9
    assert result[0]["vs_previous_ci_low"] == "-0.01"
    assert result[0]["vs_previous_delta"] == "0.04" and result[0]["delta"] == "0.08"
    assert result[0]["method"] == "document_guard"
    assert "previous" not in result[2] and result[2]["previous_method"] == ""
    assert result[-1]["vs_single_delta"] == "0.0"
    assert result[-1]["pp6"] == result[-1]["whole"] == result[-1]["previous"] == "0.64"


def test_unreported_cohort_missing_method_and_duplicate_scores_are_rejected():
    rows = _group()
    with pytest.raises(ValueError, match="coverage"):
        comparisons(rows)
    with pytest.raises(ValueError, match="Duplicate"):
        comparisons(rows + rows, complete=False)
    with pytest.raises(ValueError, match="Incomplete"):
        comparisons(rows[1:], complete=False)
    with pytest.raises(ValueError, match="reader"):
        comparisons([r for r in rows if r["model"] != "ovis"], complete=False)


@pytest.mark.parametrize("key,value", [
    ("n", "200"), ("delta", "0"), ("base_perfect", "15"), ("ci_low", "nan"),
    ("direct", "0"), ("dropped", "4"), ("hit_rate", "0.21"),
])
def test_incompatible_measurements_cannot_enter_the_table(key, value):
    data = _group(True)
    next(r for r in data if r["method"] == "spanning_fields")[key] = value
    with pytest.raises(ValueError):
        comparisons(data, complete=False)


def test_no_substitution_of_replay_for_direct_grid_measurement():
    rows = _group(True)
    for row in rows:
        if "direct" in row:
            row.update(direct="0", direct_differences="")
    with pytest.raises(ValueError, match="direct grid"):
        comparisons(rows, complete=False)


@pytest.mark.parametrize("cohort,n,line", [
    ("vis_dev", 90, True), ("vis_reserve", 51, True), ("hme_all", 100, False),
])
def test_historical_small_group_denominators(cohort, n, line):
    rows = [dict(r, cohort=cohort, n=str(n)) for r in _group(line)]
    result = comparisons(rows, complete=False)
    assert len(result) == (6 if line else 3)
    assert {r["cohort"] for r in result} == {cohort}
    with pytest.raises(ValueError, match="coverage"):
        comparisons([dict(r, n=str(n - 1)) for r in rows], complete=False)

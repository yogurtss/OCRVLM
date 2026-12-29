import pytest

from ocr_mech.interventions import revised_review, scope_review
from ocr_mech.report.evidence_tables import MODELS
from ocr_mech.report.revisions import assemble, render


def _cells(model, n=508):
    # Equal scores can hide a loss and a gain on two different inputs.
    for ref, method in [
        ("baseline", "baseline"), ("baseline", "cover_lines"), ("baseline", "ctc_only"),
        ("baseline", "grid_fields"), ("baseline", "spanning_fields"),
        ("spanning_fields", "grid_fields"),
    ]:
        pair = ref != "baseline"
        yield dict(
            cohort="cells", dataset="VisCGEC", task="text", protocol="dataset", model=model,
            n=n, groups=n, metric="cer", chars=1000, edits=20, cer=0.02,
            reference=ref, method=method, delta=0, wins=int(pair), losses=int(pair),
            changed=2 if pair or method == "grid_fields" else 0,
            base_perfect=488, perfect=488, rescued=int(pair), harmed=int(pair),
            ci_low=-0.002 if pair else 0, ci_high=0.002 if pair else 0,
        )


def _formula(model):
    return dict(
        cohort="hme_dev", dataset="OCRBench-HME100k", task="formula", protocol="dataset",
        model=model, n=25, groups=25, direction="up", metric="hit_rate", scope="formula",
        method="document_guard", baseline=0.80, score=0.84, delta=0.04, ci_low=0, ci_high=0.12,
        perfect=21, base_perfect=20, changed=2, wins=1, losses=0, rescued=1, harmed=0,
    )


def test_locked_choices_do_not_depend_on_the_reader():
    expected = {"line": "grid_fields", "word": "gap_once", "paragraph": "block_check",
                "formula": "document_guard", "table": "document_evidence_preserve"}
    for scope, name in expected.items():
        assert revised_review.resolve(scope, "revised") == name
        assert revised_review.resolve(scope, "review") == scope_review.METHODS[scope]
        assert revised_review.resolve(scope, "baseline") == "baseline"


def test_distinguish_identical_action_and_same_total():
    data = [row for model in MODELS for row in _cells(model)]
    fixed = [_formula(model) for model in MODELS]
    report = assemble(fixed, data, complete=False)
    assert len(report) == 6
    for r in report:
        assert r["review"] == r["revised"]
        if r["scope"] == "line":
            assert r["vs_review_changed"] == 2
            assert r["vs_review_harmed"] == r["vs_review_rescued"] == 1
            assert r["vs_review_ci_low"] == -0.002
            assert r["vs_baseline_ci_low"] == 0
        else:
            assert r["execution"] == "identical"
            assert r["vs_review_base_perfect"] == r["vs_review_perfect"] == 21
            assert r["vs_review_changed"] == 0
            assert r["vs_baseline_rescued"] == 1
    with pytest.raises(ValueError, match="coverage"):
        render(report)
    with pytest.raises(ValueError, match="coverage"):
        assemble(fixed, data)


@pytest.mark.parametrize("field,value", [
    ("n", 507), ("dropped", 1), ("groups", 40), ("delta", 0.1), ("base_perfect", 487),
    ("ci_low", float("nan")), ("perfect", 489), ("metric", "other"), ("cer", 0.05),
])
def test_bad_retest_pairs_fail_closed(field, value):
    rows = [row for model in MODELS for row in _cells(model)]
    rows[-1][field] = value
    with pytest.raises((ValueError, KeyError)):
        assemble([], rows, complete=False)


def test_missing_or_duplicate_retest_pairs():
    rows = [row for model in MODELS for row in _cells(model)]
    for bad in (rows[:-1], rows + rows[:1], rows[6:], [r for r in rows if r["method"] != "ctc_only"]):
        with pytest.raises(ValueError):
            assemble([], bad, complete=False)


def test_wrong_scope_method_and_inverted_direction():
    for override in ({"method": "block_check"}, {"direction": "down"}, {"delta": -0.04}):
        with pytest.raises(ValueError):
            assemble([dict(_formula(m), **override) for m in MODELS], [], complete=False)

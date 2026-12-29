from pathlib import Path

import pytest


@pytest.fixture
def history(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import verify_miniset_history
    return verify_miniset_history


def base():
    return dict(model="ovis", cohort="lines_183", dataset="VisCGEC", task="text",
                n="2", groups="2", part="all", metric="cer", chars="37",
                method="cover_lines", protocol="dataset", cer="0.1", changes="2")


def test_reproduction_only_counts_reported_native_comparisons(history):
    row = base()
    methods = history.published([row, dict(row, part="dev"), dict(row, protocol="matrix"),
                                 dict(row, method="some_other_method")])
    assert list(methods.values()) == [row]
    with pytest.raises(ValueError, match="duplicate"):
        history.published([row, row])
    with pytest.raises(ValueError, match="protocol"):
        history.published([dict(row, protocol="v15")])


def test_distinguish_changed_secondary_and_primary_scores(history):
    old = base()
    result = dict(n=2, groups=2, task="text", dataset="VisCGEC", metric="cer",
                  chars=37, cer=0.1, changes=1)
    check = history.match(old, result)
    assert check["matched"] == 1 and not check["all_matched"]
    assert check["changed_fields"] == "changes"
    assert history.match(old, dict(result, changes=2))["all_matched"]
    assert history.match(old, dict(result, cer=0.2))["delta"] == pytest.approx(0.1)
    with pytest.raises(ValueError, match="denominator"):
        history.match(old, dict(result, chars=28))

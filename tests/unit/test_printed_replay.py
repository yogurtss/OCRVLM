from pathlib import Path

import pytest


@pytest.fixture
def readout(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import verify_printed_agreement
    return verify_printed_agreement.observation


def observations():
    base = dict(pred="see today", at_limit=False)
    crop = dict(line="taday", raw="taday", rgb="today", bgr="today", gap="today",
                spaced="today", span=[4, 9], box=[3, 2, 18, 12])
    edits = [dict(start=4, end=9, old="today", new="taday", box=crop["box"])]
    direct = dict(pred="see taday", at_limit=False, checked=1, triggers=1, edits=edits)
    return base, direct, [dict(text="see taday", words=[crop])]


def test_compare_boxes_even_if_predictions_are_identical(readout):
    base, direct, regions = observations()
    matched = readout(base, direct, regions)
    assert not matched["different_edits"] and matched["exhaustive_edits"] == 1
    shifted = dict(direct, edits=[dict(direct["edits"][0], box=[5, 2, 20, 12])])
    result = readout(base, shifted, regions)
    assert result["different_edits"] and not result["different_text"]


def test_count_budget_rejection_separately_and_validate_output(readout):
    base, direct, regions = observations()
    reject = dict(direct, pred=base["pred"], edits=[], triggers=0, reason="budget_or_encoding")
    result = readout(base, reject, regions)
    assert result["different_text"] and not result["unaccounted_text"]
    assert readout(base, dict(reject, reason=""), regions)["unaccounted_text"]
    with pytest.raises(ValueError, match="truncated"):
        readout(dict(base, at_limit=True), direct, regions)
    with pytest.raises(ValueError, match="Bad direct"):
        readout(base, dict(direct, pred="see yesterday"), regions)

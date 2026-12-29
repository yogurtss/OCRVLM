import pytest

from ocr_mech.data.edge_pairs import LEVELS
from ocr_mech.metrics.stop_masks import READS, summarize


def test_full_neighbor_is_scored_as_required_output():
    a, b = "这是正确的", "另外一段"
    pairs = [(dict(sample_id="a", gt=a), dict(sample_id="b", gt=b))]
    item = dict(target="a", donor="b", reads={})
    for level in LEVELS:
        item["reads"][level] = {method: a if method == "center_both" else a + b for method in READS}
    rows = {r["test"]: r for r in summarize([item], pairs, "x") if r["method"] == "center_both"}
    assert rows["full"]["donor_lost"] == rows["full"]["losses"] == 1
    assert rows["full"]["target_lost"] == 0
    assert rows["three_quarters"]["wins"] == 1
    assert rows["three_quarters"]["edits"] == 0
    del item["reads"]["full"]
    with pytest.raises(ValueError, match="conditions"):
        list(summarize([item], pairs, "x"))
    with pytest.raises(ValueError, match="donor"):
        list(summarize([dict(item, donor="other")], pairs, "x"))

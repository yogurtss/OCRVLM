from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from audit_ranked_costs import rank, summarize


def item(old, new, edits):
    def same(value):
        return dict.fromkeys(rank.METHODS, value)

    return dict(
        texts={rank.policy.PARENT: old, **same(new)}, strips=2, words=3,
        selected=same(1), auxiliary_calls=same(5), checks=same(1),
        edits=same(edits), verified=same(1),
    )


def test_deduped_ranked_budget_separates_new_target_and_damage():
    box = [1, 1, 9, 4]
    edit = dict(start=0, end=4, old="some", new="sone", box=box, support=["rgb", "line"])
    data = {"A": item("some", "sone", [edit]), "B": item("some", "sone", [edit])}
    target = dict(visible="sone", prior="some", bbox_crop=box)
    gt = {"A": dict(source="chaos_bench_block", spans=[target]),
          "B": dict(source="ordinary", gt="some")}
    rows = summarize(data, gt)
    assert len(rows) == 6
    for row in rows:
        assert row["gained"] == row["position"] == row["iou_half"] == 1
        assert row["ordinary_changed"] == row["worse"] == 1
        assert row["saved"] == -1 and row["auxiliary_calls"] == 10
    data["A"]["selected"][rank.PRIMARY] = 2
    with pytest.raises(ValueError, match="Same-cost"):
        summarize(data, gt)


def test_cost_table_refuses_unchecked_primary_and_bad_accounting():
    d = {"A": item("some", "sone", [])}
    gt = {"A": dict(source="ordinary", gt="some")}
    d["A"]["verified"][rank.PRIMARY] = 0
    with pytest.raises(ValueError, match="consistency"):
        summarize(d, gt)
    d["A"]["auxiliary_calls"][rank.PRIMARY] = 3
    with pytest.raises(ValueError, match="budget"):
        summarize(d, gt)
    with pytest.raises(ValueError, match="Unmatched"):
        summarize({}, gt)

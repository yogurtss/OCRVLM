from pathlib import Path

import pytest


@pytest.fixture
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import build_cell_retest
    import score_cell_retest

    return build_cell_retest, score_cell_retest


def test_repeat_draw_is_disjoint_from_old_targets_neighbors_and_reserved(scripts):
    build, _ = scripts
    labels = ["中文笔画相同的字符也可能重复"] * (80 * 70)
    labels[52 * 80 : 68 * 80] = [None] * (80 * 16)
    exclude = {0, 1, 2, 3, 4, 5, *range(80, 156)}
    ids = build.draw(labels, exclude)
    assert ids == build.draw(labels, exclude)
    assert len(ids) == len(set(ids)) == (70 - 16) * 4
    assert not set(ids) & exclude and set(ids[4:8]) == set(range(156, 160))
    assert not any(52 <= i // 80 < 68 for i in ids)


def tables(score):
    return {
        k: {str(i): dict(pred="甲乙", masked_input=i == 1 and k.startswith("spanning"), at_limit=False)
            for i in range(3)}
        for k in score.METHODS
    }


def test_masks_are_nested_and_paired(scripts):
    _, score = scripts
    values = tables(score)
    assert score.mask_decisions(values) == {"grid": set(), "spanning": {"1"}}
    values["grid_line"]["0"]["masked_input"] = True
    with pytest.raises(ValueError, match="Unpaired"):
        score.mask_decisions(values)
    values["grid_fields"]["0"]["masked_input"] = True
    with pytest.raises(ValueError, match="refused"):
        score.mask_decisions(values)


def test_grid_actual_differences_and_union_of_limits(scripts):
    _, score = scripts
    rows = [
        dict(sample_id=str(i), group_id=str(i), source="casia_hwdb2", task="text", gt="甲乙")
        for i in range(3)
    ]
    records = {m: tables(score) for m in ("paddle16", "paddle18")}
    records["paddle16"]["spanning_line"]["1"]["pred"] = "甲丙"
    records["paddle16"]["spanning_line"]["0"]["pred"] = "乙"
    records["paddle18"]["baseline"]["0"]["at_limit"] = True
    full = list(score.comparisons(rows, records, "paddle16", "all"))
    assert sum("probability" in r for r in full) == 6
    target = next(x for x in full if x["reference"] == "spanning_line")
    assert target["n"] == 3 and target["changes_elsewhere"] == target["changes_on_disagreement"] == 1
    filtered = list(score.comparisons(rows, records, "paddle16", "omit_limits"))
    assert all("probability" not in r for r in filtered)
    target = next(x for x in filtered if x["reference"] == "spanning_line")
    assert target["n"] == 2 and target["dropped"] == 1
    assert target["changes_elsewhere"] == 0 and target["changes_on_disagreement"] == 1

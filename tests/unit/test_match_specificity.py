import pytest

from ocr_mech.metrics import match_specificity as m


def test_break_on_punctuation_in_prediction_or_reference():
    for pred, donor in [("早上，好啊", "早上好啊"), ("早上好啊", "早上\n好啊")]:
        hits = dict(m.claims(pred, "正文内容", donor, "全然无关"))
        assert hits["original", 4] == hits["unshared", 4] == (1, 0)
        assert hits["continuous", 4] == hits["strict", 4] == (0, 0)


def test_overlap_with_target_or_second_neighbor():
    hits = dict(m.claims("上层储量居国内第二", "居国内第二", "储量居国", "其它文字"))
    assert hits["original", 4] == hits["continuous", 4] == (1, 0)
    assert hits["unshared", 4] == hits["strict", 4] == (0, 0)
    same = dict(m.claims("目标之外", "题干", "目标之外", "对照来源", ["目标之外"]))
    assert same["original", 4] == (1, 0)
    assert same["strict", 4] == (0, 0)


def test_control_overlap_filtered_symmetrically():
    hits = dict(m.claims("项目名称", "正文内容", "一项目名称", "二项目名称"))
    assert hits["original", 4] == (1, 1)
    assert hits["strict", 4] == (0, 0)


def test_repeated_target_overlap_allows_separate_unambiguous_copy():
    out = dict(m.claims("储量居国内第二。储量居国", "居国内第二", "储量居国", "标题"))
    assert out["strict", 4] == (1, 0)
    assert out["strict", 6] == (0, 0)


def test_long_contiguous_nfkc():
    out = dict(m.claims("ＡＢＣＤ１２３４", "完全不同", "ABCD1234", "新闻稿件"))
    assert all(item == (1, 0) for item in out.values())


def test_natural_keeps_empty_and_double_sided_units():
    rows = [dict(sample_id="x", meta=dict(row_index=0), gt="正文内容", group_id="a")]
    labels = ["正文内容", "来源一号", "来源二号", "不在其中"]
    links = {0: dict(above=dict(donor=1, control=3), below=dict(donor=2, control=3))}
    table = list(m.natural(rows, {"x": dict(pred="来源一号")}, links, labels))
    assert all(row["n"] == 2 and row["groups"] == 1 for row in table)
    assert table[0]["effect"] == 0.5 and table[-1]["effect"] == 0
    with pytest.raises(ValueError):
        list(m.natural(rows, {}, links, labels))


def test_exchange_to_new_source_is_positive_for_both_directions():
    reads = {
        "original": dict(pred="正确来源"),
        "swapped": dict(pred="另一来源"),
        "blank": dict(pred=""),
        "swapped_filtered": dict(pred=""),
        "swapped_reflected": dict(pred=""),
    }
    expected = {k: dict(own=int(k == "original"), alien=int(k == "swapped")) for k in reads}
    obs = m.direction(reads, expected, "主文本", "正确来源", "另一来源", ())
    table = list(m.exchanged([[obs, obs]]))
    assert table[0]["effect"] == table[0]["high"] == 1.0
    assert table[0]["n"] == 2 and table[0]["groups"] == 1
    with pytest.raises(ValueError):
        list(m.exchanged([[obs]]))

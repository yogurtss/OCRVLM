import pytest

from ocr_mech.metrics.line_reuse import EarlierLines, audit, subsets


def example(index, name, text, *, split="test", group="f01"):
    return dict(
        sample_id=name, image=f"{name}.png", pixel_sha256=f"rgb-{name}", group_id=group,
        source="casia_hwdb2", meta={"row_index": index}, gt=text, split=split,
    )


def test_disjoint_ids_can_share_native_text_and_an_earlier_neighbor():
    prev = EarlierLines()
    first = example(1, "a", "物理学是自然科学之一。")
    prev.include([first], {("test", 1): {"above": dict(donor=2, control=3)}})
    rows = [
        example(2, "b", "新的任意文字都能使用。"),
        example(3, "c", "物理学是自然科学之一！"),
        example(4, "d", "物理学是自然科学中的一门学科。"),
        example(7, "e", "独立检查另一套样本。"),
        example(9, "f", "这几个字。"),
        example(10, "g", "试看文章能否完全分开。"),
    ]
    links = {("test", r["meta"]["row_index"]): {} for r in rows}
    links["test", 7] = {"below": dict(donor=1, control=11)}
    detail = prev.scan(rows, links)
    result = audit(rows, detail)
    assert result["same_reference"] == 1 and result["shared_phrase"] == 2
    assert result["short"] == 1 and result["seen_group"] == 6
    assert result["earlier_neighbor"] == result["earlier_control"] == result["linked_to_prior"] == 1
    assert result["novel_text"] == 3 and result["reduced"] == 1
    assert dict(subsets(rows, detail))["reduced"] == [rows[-1]]


def test_file_positions_are_namespaced_and_pairing_is_checked():
    old = EarlierLines()
    row = example(1, "a", "内容一")
    old.include([row], {})
    a = example(1, "b", "内容二", split="validation")
    details = old.scan([a], {("validation", 1): {}})
    assert "test" not in dict(subsets([a], details))
    with pytest.raises(ValueError, match="index"):
        old.scan([dict(a, split="test")], {("test", 1): {}})
    with pytest.raises(ValueError, match="registered"):
        old.scan([a], {})
    with pytest.raises(ValueError, match="image"):
        old.scan([dict(a, pixel_sha256=row["pixel_sha256"])], {})
    with pytest.raises(ValueError, match="order"):
        audit([row], details)


def test_document_reuse_and_original_test_cases():
    prior = EarlierLines()
    row = dict(example(1, "a", "训练行"), source="viscgec", meta={"orig_split": "train"})
    prior.include([row], {})
    rows = [
        dict(row, sample_id=name, pixel_sha256=name, image=name + ".png", meta={"orig_split": split})
        for name, split in [("b", "train"), ("c", "test")]
    ]
    details = prior.scan(rows, {})
    assert dict(subsets(rows, details))["test"] == [rows[1]]
    assert audit(rows, details)["seen_group"] == 2
    with pytest.raises(ValueError, match="Overlapping"):
        prior.include([*rows, *rows], {})

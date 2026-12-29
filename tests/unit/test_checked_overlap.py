from fractions import Fraction
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import audit_checked_mini as audit


def test_exclude_sibling_pages_and_real5_together_but_keep_other_sources():
    def item(key, source, group):
        return dict(group_id=group, sample_id=key, image=key+".png", source=source)
    left = [item("A", "omnidocbench_block", "omnidoc_book_001_p9")]
    right = [
        item("B", "real5_omnidocbench_block", "book_001_page_7.jpg"),
        item("C", "viscgec", "book_001_page_7.jpg"),
        item("D", "chaos_bench_block", "book_001_page_7.jpg"),
    ]
    cases = [SimpleNamespace(key=r["sample_id"], kind=k)
             for r, k in zip(right, ["formula", "line", "paragraph"])]
    shared = audit.overlap(left, right)
    assert shared == {("document", "omnidoc_book_001")}
    assert audit.batches(right, cases, shared, paragraphs=True) == {
        ("chaos_bench_block", "paragraph"): [right[-1]],
    }
    assert len(audit.batches(right, cases, shared)) == 2
    with pytest.raises(ValueError):
        audit.batches(right, cases[::-1], shared)
    for key in ("sample_id", "image"):
        with pytest.raises(ValueError):
            audit.overlap(left, [dict(right[0], **{key: left[0][key]})])


def test_incremental_family_is_complete():
    r = [dict(exact=Fraction(1, 8)), dict(exact=Fraction(3, 4))]
    with pytest.raises(ValueError):
        list(audit.adjusted(r, 3))
    assert [v["p_holm"] for v in audit.adjusted(r, 2)] == [0.25, 0.75]


def test_export_paired_counts_for_separate_mini_runs():
    from ocr_mech.report.explorer import pack
    rows, cases, outputs = [], [], {}
    for i, (raw, middle, final) in enumerate([("top", "tcp", "tcp"), ("top", "top", "tcp")]):
        key = str(i)
        rows.append(dict(sample_id=key, group_id=key, task="text", source="chaos_bench_block",
                         spans=[dict(visible="tcp", prior="top")]))
        cases.append(SimpleNamespace(key=key, kind="paragraph"))
        outputs[key] = dict(original=raw, spaced=middle, pred=final)
    packed = list(pack(r for s in ("lock", "dev")
                       for r in audit.panels(rows, cases, outputs, "ovis", s, None)))
    assert [p["cohort"] for p in packed] == ["checked_lock", "checked_dev"]
    assert packed[0]["models"]["ovis"]["rows"]["checked"][-2:] == [2, 0]
    assert packed[1]["models"]["ovis"]["rows"]["spaced_check"][-2:] == [1, 0]


def test_target_attribution_uses_the_same_receipt(tmp_path):
    inputs, data, rows, cases = {}, {}, [], []
    for i, new in enumerate(["thcre", "there"]):
        word = "there"
        key = str(i)
        path = tmp_path / "ovis" / "checked" / f"{i:03d}.json"
        box = [0, 0, 30, 12]
        edit = dict(start=0, end=5, old=word, new=new, box=box)
        row = dict(strict=word, pred=new, carried_changes=[],
                   checked_changes=[edit] if word != new else [])
        audit.save(path, dict(result=row))
        inputs[str(path)] = audit.digest(path)
        data[key] = dict(spaced=word, pred=new)
        cases.append(SimpleNamespace(index=i, key=key))
        rows.append(dict(source="chaos_bench_block", sample_id=key, group_id=key,
                         spans=[dict(visible="thcre", prior=word, bbox_crop=box)]))
    old, checked = list(audit.targets(tmp_path, "ovis", rows, cases, data, inputs))
    assert old["method"] == "spaced" and old["whole"] == 0
    assert checked["iou_half"] == checked["gained"] == 1
    path.write_text("{}")
    with pytest.raises(ValueError):
        list(audit.targets(tmp_path, "ovis", rows, cases, data, inputs))

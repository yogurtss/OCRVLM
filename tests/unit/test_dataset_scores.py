import sys
from pathlib import Path

import pytest

from ocr_mech.config import digest, save
from ocr_mech.data.server import write_rows
from ocr_mech.metrics.dataset_scores import (
    CASIA,
    VIS,
    compare,
    evaluate,
    hme_hit,
    line_counts,
    line_summary,
    paired_ci,
)
from ocr_mech.metrics.omni_upstream import PRE16, prepare

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from score_dataset_metrics import first_line_only, matrix_data, report


def row(i, gt, source="viscgec", task="text", page="p"):
    return {
        "source": source,
        "task": task,
        "gt": gt,
        "sample_id": str(i),
        "group_id": page,
        "meta": {"parent_page": page, "orig_split": "test", "kind": "typo"},
    }


def predictions(*texts):
    return {str(i): {"pred": t} for i, t in enumerate(texts)}


def test_viscgec_corpus_denominator_raw_and_line_local_multisets():
    counts = [line_counts("甲", ""), line_counts("乙 丙", "甲乙 丙")]
    stats = line_summary(VIS, counts)
    assert stats["cer"] == 2 / 4
    assert stats["char_accuracy"] == 0
    # A missing glyph on one line cannot be credited on another line.
    assert stats["precision"] == stats["recall"] == stats["f1"] == 3 / 4
    assert line_summary(VIS, [line_counts("a b", "ab")])["cer"] == 1 / 3
    assert line_summary(VIS, [line_counts("x", "")])["f1"] == 0


def test_casia_rate_distinguishes_insertion_even_when_ar_is_negative():
    scores = line_summary(CASIA, [line_counts("甲乙", "甲乙甲甲甲")])
    assert scores["ar"] == -0.5
    assert scores["cr"] == 1
    assert scores["insertions"] == 3
    # Two substitutions take precedence over a tied deletion plus insertion.
    assert line_counts("甲乙", "乙甲")[2:4] == (2, 0)
    with pytest.raises(ValueError):
        line_counts("", "missing")


def test_hme_substring_case_sensitive_alternative_and_spacing():
    r = {"gt": "A _ { 1 }", "meta": {"alternatives": ["A _ 1"]}}
    assert hme_hit(r, "Answer: $ A\n_1 $") == 1
    assert hme_hit(r, "A_{1}") == 1
    assert hme_hit(r, "a_{1}") == 0
    assert hme_hit(r, "A\t_1") == 0
    with pytest.raises(ValueError):
        hme_hit({"gt": "  "}, "x")


def test_page_means_and_pairwise_preservation_include_unmodified_regions():
    rows = [
        row(0, "abcd", "omnidocbench_block"),
        row(1, "ab", "omnidocbench_block"),
        row(2, "abcd", "omnidocbench_block", page="q"),
    ]
    a = evaluate(rows, predictions("ab", "ab", "abcd"))
    b = evaluate(rows, predictions("abcd", "ab", "abcde"))
    assert a[0]["text_edit"] == pytest.approx(1 / 6)
    assert b[0]["text_edit"] == pytest.approx(0.1)
    stats = compare(a, b, interval=True)
    assert (stats["base_perfect"], stats["rescued"], stats["harmed"]) == (2, 1, 1)
    assert (stats["wins"], stats["losses"]) == (1, 1)
    assert (stats["ci_low"], stats["ci_high"]) == pytest.approx((-1 / 3, 0.2))


def test_table_teds_is_per_table_and_html_edit_per_page():
    rows = [
        row(i, "x", "real5_omnidocbench_block", "table", page=p)
        for i, p in enumerate(["p", "p", "q"])
    ]
    pairs = {"a": (0.25, 1, 3, 4), "b": (1, 1, 0, 6), "c": (1, 1, 0, 3)}
    stats = evaluate(rows, predictions("a", "b", "c"), lambda d, t, g, p: pairs[p])[0]
    assert stats["teds"] == 0.75
    assert stats["teds_s"] == 1
    assert stats["table_edit"] == 0.15 and stats["pages"] == 2


def test_cluster_interval_must_recompute_the_character_ratio():
    before = [("a", 1, 1), ("a", 0, 9), ("b", 2, 20)]
    after = [("a", 0, 1), ("a", 0, 9), ("b", 0, 20)]
    assert paired_ci(before, after, draws=100) == pytest.approx((-0.1, -0.1))
    with pytest.raises(ValueError):
        paired_ci(before, after[::-1])


def test_mixed_or_duplicate_rows_cannot_be_averaged():
    r = row(0, "A")
    with pytest.raises(ValueError, match="Mixed"):
        evaluate([r, row(1, "B", "casia_hwdb2")], predictions("A", "B"))
    with pytest.raises(ValueError, match="unique"):
        evaluate([r, r], predictions("A"))


def test_report_splits_by_dataset_and_exposes_matched_contrasts():
    rows = [row(0, "A"), dict(row(1, "B", "casia_hwdb2"), tier="simple")]
    systems = {
        "baseline": predictions("X", "B"),
        "cover_lines": predictions("A", "B"),
        "span_whole": predictions("A", "C"),
    }
    matched = []
    scores = list(report("paddle18", "test", rows, systems, None, matched))
    assert {r["part"] for r in scores} == {"all", "target", "orig_test", "simple"}
    assert len(matched) == 2
    assert [r["delta"] for r in matched] == [0, 1]
    assert all(r["reference"] == "span_whole" for r in matched)


def test_manifest_and_ids_checked_before_scoring(tmp_path):
    root = tmp_path / "test"
    run = root / "paddle18"
    run.mkdir(parents=True)
    manifest = root / "manifest.jsonl"
    write_rows(manifest, [row(0, "x")])
    write_rows(run / "baseline.jsonl", [dict(row(1, "x"), pred="x")])
    save(
        run / "run.json",
        {
            "manifest_sha256": digest(manifest),
            "seed": 2,
            "runtime": {},
            "model": {},
            "methods": {"baseline": {}},
        },
    )
    with pytest.raises(ValueError, match="ID match"):
        matrix_data(tmp_path, "paddle18", ["test"], tmp_path, {})
    write_rows(manifest, [row(1, "x")])
    with pytest.raises(ValueError, match="Stale"):
        matrix_data(tmp_path, "paddle18", ["test"], tmp_path, {})


def test_prefix_diagnostic_preserves_other_changes_in_the_original_read():
    assert first_line_only("ignored\nold", "new") == "old"
    assert first_line_only("old", "added\nnew") == "added\nold"
    assert first_line_only("old", "new") == "old"
    assert first_line_only("old", "a\nb\nnew") == "old"


def test_preparation_fails_closed_on_unexpected_upstream_source(tmp_path):
    path = tmp_path / PRE16
    path.parent.mkdir(parents=True)
    path.write_text("unexpected", encoding="utf8")
    with pytest.raises(ValueError, match="Unexpected file"):
        prepare(tmp_path)
    assert path.read_text() == "unexpected"

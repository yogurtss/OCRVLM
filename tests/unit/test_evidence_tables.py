from pathlib import Path

import pytest

from ocr_mech.report.evidence_tables import MODELS, native, read_csv, supplement_documents, write_table


def _inputs():
    return [
        dict(
            cohort="test",
            model=model,
            task="text",
            protocol="dataset",
            dataset="VisCGEC",
            method=method,
            reference="baseline",
            n="2",
            groups="1",
            metric="cer",
            cer="0.2" if method == "baseline" else "0.1",
            chars="10",
            edits="2" if method == "baseline" else "1",
            delta="0" if method == "baseline" else "-0.1",
            wins="0" if method == "baseline" else "1",
            losses="0",
            harmed="0",
            rescued="0",
            base_perfect="1",
            perfect="1",
            text="private",
        )
        for model in MODELS
        for method in ("baseline", "clipped_line")
    ]


def test_native_table_uses_match_counts_and_does_not_export_text(tmp_path: Path):
    path = tmp_path / "scores.csv"
    assert write_table(native(_inputs(), "lines"), path) == 6
    assert "private" not in path.read_text()
    values = list(read_csv([path]))
    assert values[1]["delta"] == "-0.1" and values[1]["score"] == "0.1"
    assert values[1]["model"] == "paddle18" and values[1]["chars"] == "10"


@pytest.mark.parametrize("field", ["n", "edits", "delta", "groups", "wins", "rescued"])
def test_inconsistent_aggregates_are_rejected(field):
    rows = _inputs()
    rows[1][field] = "99"
    with pytest.raises(ValueError):
        list(native(rows, "lines"))


def test_refuse_duplicates_or_missing_models_but_keep_genuine_older_controls():
    rows = _inputs()
    with pytest.raises(ValueError, match="Duplicate"):
        list(native(rows + [rows[0]], "lines"))
    with pytest.raises(ValueError, match="Incomplete"):
        list(native(rows[:-1], "lines"))
    records = rows[::2] + [dict(rows[1], method="document_fusion")]
    actual = list(native(records, "documents"))
    assert len(actual) == 4
    assert {x["model"] for x in actual if x["method"] == "document_fusion"} == {"paddle18"}

def test_export_distinguishes_direct_grid_runs_from_replay():
    rows = _inputs()
    for r in rows[1::2]:
        r.update(
            method="grid_fields", direct="0", masked_before="1", grid_veto="1",
            unmasked_differences="0", direct_differences="",
        )
    assert list(native(rows, "lines"))[1]["direct"] == "0"
    rows[1]["direct"] = "1"
    with pytest.raises(ValueError, match="direct comparison"):
        list(native(rows, "lines"))
    rows[1]["direct_differences"] = "0"
    assert list(native(rows, "lines"))[1]["direct_differences"] == "0"
    rows[1]["grid_veto"] = "2"
    with pytest.raises(ValueError, match="decision counts"):
        list(native(rows, "lines"))


def _paragraph_rows():
    raw = [
        dict(r, dataset="OmniDocBench", protocol="v16", metric="text_edit", text_edit=r["cer"])
        for r in _inputs()[::2]
    ]
    same = [{k: v for k, v in row.items() if k != "protocol"} for row in raw]
    retry = [dict(row, method="paragraph_rows") for row in same]
    return raw, same, retry


def test_matching_document_reports_share_one_baseline():
    raw, same, retry = _paragraph_rows()
    actual = list(native(supplement_documents(iter(raw), [same + retry]), "documents"))
    assert len(actual) == 6 and {r["protocol"] for r in actual} == {"v16"}
    assert sum(r["method"] == "paragraph_rows" for r in actual) == 3


@pytest.mark.parametrize("field", ["n", "groups", "metric", "text_edit", "base_perfect", "wins"])
def test_attempt_to_merge_conflicting_document_references(field):
    raw, same, retry = _paragraph_rows()
    same[0][field] = "invalid"
    with pytest.raises(ValueError):
        supplement_documents(raw, [same + retry])


def test_disallow_ambiguous_or_incomplete_document_protocol():
    raw, same, retry = _paragraph_rows()
    for primary, extra in (
        (raw, retry),
        (raw, same + same),
        (raw, []),
        (raw + [dict(r, protocol="v15") for r in raw], same + retry),
        (raw[1:], same),
    ):
        with pytest.raises(ValueError):
            supplement_documents(primary, [extra])

def test_supplement_publishes_all_revisions_without_changing_originals():
    raw = _inputs()
    base = raw[::2]
    additions = [
        [dict(r, method=name) for r in raw[1::2]]
        for name in ("revised", "block_check", "local_first", "spaced_check", "distributed")
    ]
    results = list(native(supplement_documents(base, additions), "documents"))
    assert len(results) == 18
    assert [r["score"] for r in results if r["method"] == "baseline"] == ["0.2"] * 3
    additions[-1].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        list(native(supplement_documents(base, additions), "documents"))

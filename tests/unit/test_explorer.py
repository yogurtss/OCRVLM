from pathlib import Path

import pytest

from ocr_mech.report.explorer import METRICS, build_explorer, cdm_rows, pack, word_rows
from ocr_mech.report.evidence_tables import write_table


def example():
    source = dict(
        cohort="transfer",
        dataset="VisCGEC",
        task="text",
        protocol="dataset",
        model="ovis",
        metric="cer",
        n="4",
        groups="3",
        base_perfect="1",
        raw_text="omitted",
        image_path="/private/path",
    )
    return [
        dict(source, method="baseline", score="0.2", delta="0", perfect="1", rescued=0, harmed=0),
        dict(
            source,
            method="test",
            score=".1",
            delta="-.1",
            ci_low="-.2",
            ci_high=".1",
            perfect="2",
            rescued=2,
            harmed=1,
        ),
    ]


def test_metric_direction_and_cohort_not_pooled():
    rows = example()
    charts = list(pack(rows + [dict(r, cohort="vis_cover") for r in rows]))
    assert len(charts) == 2
    assert METRICS["cer"][1] == -1 and METRICS["ar"][1] == 1
    assert charts[0]["models"]["ovis"]["rows"]["test"] == [0.1, -0.1, -0.2, 0.1, 2, 1]


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("groups", "2"),
        ("n", "5"),
        ("rescued", "0"),
        ("reference", "other"),
        ("harmed", "-1"),
        ("perfect", 3),
        ("ci_low", "nan"),
        ("ci_high", "-1"),
        ("delta", ".1"),
        ("metric", "bad"),
        ("model", "bad"),
    ],
)
def test_checks_before_display(field, bad):
    rows = example()
    rows[1][field] = bad
    with pytest.raises(ValueError):
        list(pack(rows))


def test_cdm_excludes_reference_self(tmp_path):
    path = tmp_path / "cdm.csv"
    write_table([dict(method=k, cdm="1") for k in ("baseline", "reference_self")], path)
    assert [r["method"] for r in cdm_rows([path])] == ["baseline"]


def test_word_boxes_are_not_pooled_with_synthetic_pairs(tmp_path):
    path = tmp_path / "votes.csv"
    common = dict(
        method="raw",
        kind="all",
        n="5",
        exact="2",
        accuracy=".4",
        rescued="0",
        harmed="0",
        low="0",
        high="0",
    )
    write_table([dict(common, suite=s) for s in ("repeat", "matched_repeat", "ordinary")], path)
    assert [row["dataset"] for row in word_rows([path])] == ["CHAOS-Bench", "FUNSD"]
    write_table([dict(common, suite="repeat", exact="1")], path)
    with pytest.raises(ValueError, match="Word accuracy"):
        list(word_rows([path]))


def test_packed_html_escapes_labels_and_whitelists_data(tmp_path):
    template = Path(__file__).parents[2] / "scripts" / "explore_evidence.html"
    output = tmp_path / "index.html"
    rows = example()
    rows[1]["method"] = "</script><div>label"
    assert build_explorer(rows, template, output) == 1
    html = output.read_text(encoding="utf8")
    for text in ["__EVIDENCE_DATA__", "/private/path", "omitted", rows[1]["method"]]:
        assert text not in html
    assert r"\u003c/script>" in html
    with pytest.raises(ValueError):
        build_explorer(rows, template, template)
    with pytest.raises(ValueError, match="duplicate"):
        list(pack(rows * 2))


def test_five_view_controls_use_their_own_baseline_and_strata(tmp_path):
    path = tmp_path / "controls.csv"
    common = dict(
        model="paddle18",
        method="raw",
        reference="raw",
        suite="controls",
        kind="letters",
        n="5",
        exact="2",
        accuracy=".4",
        rescued="0",
        harmed="0",
        low="0",
        high="0",
    )
    write_table([common, dict(common, reference="six_raw"), dict(common, kind="all")], path)
    rows = list(word_rows([path]))
    assert [row["cohort"] for row in rows] == ["controls_letters", "controls"]
    assert {r["protocol"] for r in rows} == {"five_views"}
    assert all(r["reference"] == r["method"] == "baseline" for r in rows)

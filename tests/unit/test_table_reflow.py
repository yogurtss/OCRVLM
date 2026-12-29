from ocr_mech.interventions.table_reflow import controls, differences


def example(rows):
    return (
        "<table>"
        + "".join("<tr>" + "".join("<td>" + a + "</td>" for a in row) + "</tr>" for row in rows)
        + "</table>"
    )


def test_wrapped_header_or_legitimate_new_row():
    a = example([["home team", "away team"], ["22", "31"]])
    b = example([["home", "away"], ["team", "team"], ["22", "31"]])
    c = example([["home", "away"], ["actual", "forecast"], ["22", "31"]])
    assert differences(a, b)["reflow"]
    assert controls(a, b)["preserve"] == a
    assert controls(a, c)["preserve"] == c
    assert controls(a, c)["preserve_structure"] == a


def test_paddle_empty_vs_merged():
    a = "<fcel>title<lcel><nl><fcel>x<fcel>y<nl>"
    b = a.replace("<lcel>", "<ecel>")
    assert controls(a, b)["preserve"] == a


def test_notation_switch_and_lost_digit():
    a = example([[r"$\alpha$", "19"]])
    b = example([["α", "19"]])
    c = example([[r"$\alpha$", "18"]])
    assert controls(a, b)["notation"] == a
    assert controls(a, c)["preserve"] == a
    assert controls(a, c)["notation"] == c
    assert controls(a, "no elements")["preserve"] == a

def test_archive_includes_both_omnidocbench_sources(monkeypatch, tmp_path):
    import json
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import score_table_reflow

    suites = ("mini", "real", "virgin")
    sources = ("omnidocbench_block", "omnidoc_real_plain", "real5_omnidocbench_block")
    table = example([["123"]])
    for i, (suite, source) in enumerate(zip(suites, sources, strict=True)):
        directory = tmp_path / suite / "paddle18"
        directory.mkdir(parents=True)
        row = dict(sample_id=str(i), task="table", source=source, group_id=f"a.pdf_{i}", gt=table)
        (directory.parent / "manifest.jsonl").write_text(json.dumps(row) + "\n")
        for name in ("baseline", "document_evidence", "document_extent"):
            pred = dict(pred=table, sample_id=str(i), task="table")
            (directory / (name + ".jsonl")).write_text(json.dumps(pred) + "\n")

    def metric(dataset, task, gt, pred):
        return (1., 1.)

    scores, changes = score_table_reflow.results(tmp_path, suites, "paddle18", {}, metric, True)
    base = [r for r in scores if r["cohort"] == "archive" and r["method"] == "baseline"]
    assert sorted((r["dataset"], r["n"], r["groups"]) for r in base) == [
        ("OmniDocBench", 2, 1), ("Real5-OmniDocBench", 1, 1),
    ]
    assert not changes

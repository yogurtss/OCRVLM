"""Unit tests for OTSL-to-HTML conversion and exact Zhang-Shasha TEDS / TEDS-S metrics."""

from ocr_mech.metrics.table_teds import compute_teds, otsl_to_html


def test_otsl_to_html_handles_colspan_and_rowspan():
    otsl = "<fcel>Region<fcel>Summary<lcel><nl><ucel><fcel>Q1<fcel>Q2<nl>"
    html = otsl_to_html(otsl)
    assert 'rowspan="2"' in html
    assert 'colspan="2"' in html
    gt = '<table><tr><td rowspan="2">Region</td><td colspan="2">Summary</td></tr><tr><td>Q1</td><td>Q2</td></tr></table>'
    teds, teds_s = compute_teds(gt, otsl)
    assert teds == 1.0 and teds_s == 1.0


def test_teds_vs_tedss_distinguishes_text_and_structure():
    gt = "<table><tr><td>Model</td><td>Score</td></tr><tr><td>A</td><td>95.0</td></tr></table>"
    pred_text_err = "<table><tr><td>Model</td><td>Score</td></tr><tr><td>A</td><td>12.3</td></tr></table>"
    pred_struct_err = "<table><tr><td>Model</td><td>Score</td><td>Extra</td></tr><tr><td>A</td><td>95.0</td></tr></table>"

    t_txt, ts_txt = compute_teds(gt, pred_text_err)
    assert ts_txt == 1.0
    assert 0.5 < t_txt < 1.0

    t_str, ts_str = compute_teds(gt, pred_struct_err)
    assert ts_str < 1.0
    assert t_str <= ts_str


def test_markdown_table_support():
    gt = "<table><tr><td>A</td><td>B</td></tr><tr><td>1</td><td>2</td></tr></table>"
    md = "| A | B |\n|---|---|\n| 1 | 2 |"
    teds, teds_s = compute_teds(gt, md)
    assert teds == 1.0 and teds_s == 1.0

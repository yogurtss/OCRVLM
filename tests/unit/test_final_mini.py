import csv
from pathlib import Path

import pytest

from ocr_mech.report import final_mini as report


RECORDS = Path(__file__).resolve().parents[2]/"docs"/"records"


def rows():
    with (RECORDS/"evidence"/"final-audit-scores.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_final_mini_uses_all_metrics_without_changing_direction():
    compact = report.merge(reversed(rows()))
    assert len(compact) == 60
    assert report.render(compact) == (RECORDS/"2026-12-28-mini.md").read_text(encoding="utf-8")
    with (RECORDS/"evidence"/"final-mini.csv").open(encoding="utf-8") as f:
        assert compact == list(csv.DictReader(f))


def test_cannot_average_across_missing_models_or_shift_the_denominator():
    data = rows()
    for bad in (data[1:], data+[data[0]]):
        with pytest.raises(ValueError):
            report.merge(bad)
    for field, value in (("pp6_forwards", "1"), ("gain", "nan"), ("denominator", "88")):
        with pytest.raises(ValueError):
            report.merge([dict(data[0], **{field: value}), *data[1:]])


def test_published_and_local_links(tmp_path):
    published = RECORDS/"evidence"
    links = report.report_links(RECORDS/"2026-12-28-mini.md", published/"final-mini.csv",
                                published/"final-audit-scores.csv")
    assert links in report.render(report.merge(rows()))
    summary, scores = tmp_path/"my (brief).csv", tmp_path/"scores.csv"
    for file in (summary, scores, tmp_path/"words.csv"):
        file.write_text("test", encoding="utf-8")
    local = report.report_links(tmp_path/"output"/"report.md", summary, scores)
    assert "(../my%20%28brief%29.csv)" in local and "(../scores.csv)" in local and "(../words.csv)" in local
    assert "progress.md" not in local and "distinct.csv" not in local
    assert local in report.render(report.merge(rows()), links=local)

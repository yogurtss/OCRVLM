from pathlib import Path

import pytest

from ocr_mech.report.evidence_tables import MODELS, read_csv
from ocr_mech.report.miniset_table import index, rates, render, word_table


def miniature():
    rows = []
    for m in MODELS:
        for key in ("spanning_line", "spanning_fields"):
            rows.append(dict(
                cohort="recheck", metric="ar", n="460", groups="50", scope="line",
                method=key, direction="up", dataset="CASIA-HWDB2-line", task="text",
                protocol="dataset", execution="replay", model=m, baseline="0.70", pp6="0.77",
                previous_method="cover_lines", previous="0.71", single="0.79",
                score="0.79" if key == "spanning_line" else "0.78",
                delta="0.09" if key == "spanning_line" else "0.08",
            ))
    return rows


def test_order_keeps_the_weaker_combination_and_unavailable_control():
    grouped, size = index(miniature())
    assert size == {"recheck": 460}
    assert grouped["recheck"][0].count("70.000 → 71.000 → 79.000 → 78.000") == 3
    assert rates("0", "", "-0.04") == "0.000 → — → -4.000"
    with pytest.raises(ValueError, match="Missing full"):
        render(miniature(), [])


@pytest.mark.parametrize("column,value", [
    ("model", "other"), ("pp6", "0.66"), ("n", "461"), ("score", "0.20"),
    ("baseline", "0.50"), ("previous", ""), ("groups", "5"),
])
def test_no_cross_group_mixing(column, value):
    partial = miniature()
    partial[-1][column] = value
    with pytest.raises(ValueError):
        index(partial)


def test_word_counts_come_from_real_box_summary():
    root = Path(__file__).resolve().parents[2]
    data = list(read_csv([root / "docs/records/evidence/words.csv"]))
    output = list(word_table(data))
    assert len(output) == 5
    assert "124 | 104 | 89 → 104 → 104" in output[0]
    assert "596 | 559 | 556 → 552 → 556" in output[2]
    with pytest.raises(ValueError):
        list(word_table(data + data))

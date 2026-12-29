from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from audit_region_lines import diagnose, intervals
from ocr_mech.adapters.region_ocr import parse_spots


def test_vertical_intervals_retain_generation_order_and_equal_height_boxes():
    groups = [dict(text=t, y=y) for t, y in zip("甲乙丙丁", (500, 100, 900, 500))]
    assert set(intervals(groups)) == {"乙", "甲丁", "丙", "甲乙丁", "甲丙丁", "甲乙丙丁"}


@pytest.mark.parametrize("pred,key", [("甲，乙", "lost_nfkc"), ("甲、乙", "lost_symbols"),
                                      ("甲,已", "lost_content")])
def test_width_and_content_categories_are_disjoint(pred, key):
    r = diagnose("甲,乙", "甲,乙", dict(pred=pred, truncated=False))
    assert r["lost"] and r[key] and "best_edits" not in r
    assert sum(r[k] for k in ("lost_nfkc", "lost_symbols", "lost_content")) == 1
    assert r["width_rescues"] == (key == "lost_nfkc")


def test_oracle_is_limited_to_whole_vertical_ranges():
    def spot(text, y):
        return text + f"<|LOC_0|><|LOC_{y}|>" * 4

    raw = spot("题头", 50) + spot("甲乙", 300) + spot("丙丁", 700)
    v = dict(pred="甲乙丙丁", truncated=False, raw=raw, boxes=parse_spots(raw))
    result = diagnose("甲乙", "甲乙", v)
    assert result["lost_content_recovered"] and result["best_edits"] == 0
    assert diagnose("甲", "甲", v)["best_edits"] == 1
    assert diagnose("甲乙", "丙", dict(v, truncated=True, pred=""))["saved"] == 0
    with pytest.raises(ValueError, match="selection"):
        diagnose("甲乙", "甲乙", dict(v, pred="甲乙"))
    with pytest.raises(ValueError, match="parse"):
        diagnose("甲乙", "甲乙", dict(v, boxes=[]))

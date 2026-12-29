from types import SimpleNamespace

import numpy as np
import pytest

from ocr_mech.data import line_overlap as geom
from ocr_mech.metrics.line_overlap import analyze, order


def test_detector_uses_no_reserved_rows_or_target_indices():
    assert geom.neighbors(159, 300, {2}, 3) == [156, 157, 158]
    assert geom.neighbors(2, 4, set(), 10) == [0, 1, 3]
    with pytest.raises(ValueError):
        geom.neighbors(160, 300, {2})


def test_side_prefers_closest_ink_and_control_uses_unmatched_rows(monkeypatch):
    def fake(source, dest):
        if source in (5, 7, 11):
            return dict(dy={5: -1.5, 7: -0.8, 11: 1.1}[source])

    monkeypatch.setattr(geom, "match", fake)
    links = geom.select(9, [5, 6, 7, 8, 10, 11, 12, 13], lambda x: x)
    assert links["above"]["donor"] == 7
    assert links["below"]["donor"] == 11
    assert all(v["control"] not in (5, 7, 11) for v in links.values())


def test_registered_marks_must_have_ink_in_common_and_vertical_displacement():
    pytest.importorskip("cv2")
    rng = np.random.default_rng(23)
    page = rng.integers(0, 256, (150, 200), dtype=np.uint8)
    points = np.array([(x, y) for x in range(10, 191, 20) for y in (63, 78)], np.float32)
    desc = rng.random((len(points), 128)).astype("float32")
    early = (page[:100], points, desc)
    later = (page[50:], points - [0, 50], desc)
    result = geom.match(early, later)
    assert result["dy"] == pytest.approx(-0.5)
    assert result["cosine"] == pytest.approx(1.0) and result["shifted"] < 0.9
    assert geom.match(early, early) is None
    assert geom.match(early, (255 - later[0], *later[1:])) is None


def test_requires_exclusive_ngrams_and_preserves_direction():
    top = "下午读完报纸"
    middle = "他才可以回家"
    fake = "接下来的事"
    result = order(top + middle, middle, top, fake, "above")
    assert result["target"] and result["donor"] and result["ordered"] and not result["control"]
    assert not order(middle + top, middle, top, fake, "above")["ordered"]
    assert order(middle + top, middle, top, fake, "below")["ordered"]
    assert not order(top, top, top, top, "above")["donor"]


def test_image_with_both_neighbors_is_scored_once_per_image_and_twice_per_link():
    rows = [dict(sample_id="id", group_id="g", gt="中间文字", meta=dict(row_index=12))]
    labels = {10: "邻行内容", 11: "上侧文字", 12: "中间文字", 13: "下侧文字"}
    sides = {"above": dict(donor=11, control=10), "below": dict(donor=13, control=10)}
    systems = {
        "baseline": {"id": dict(pred="上侧文字中间文字下侧文字", at_limit=False)},
        "after": {"id": dict(pred="中间文字")},
    }
    score = {(r["method"], r["part"]): SimpleNamespace(**r)
             for r in analyze(rows, systems, {12: sides}, labels)}
    assert score["baseline", "both"].donor == 2
    assert score["baseline", "both"].ordered == 2
    assert score["baseline", "matched"].n == 1
    assert score["after", "both"].target_lost == 0
    assert score["after", "matched"].saved == 8

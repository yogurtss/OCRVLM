import numpy as np
from PIL import Image
import pytest

from ocr_mech.interventions import ctc_context as check


def sample():
    parent = dict(pred="甲乙丙丁戊己庚辛壬", at_limit=False)
    text = "甲乙丙丁字己庚辛壬"
    record = dict(
        pred=text, line_read=text, route="spans", selected=1,
        regions=[[4, 5, 4, 5]],
        cover_edges=[dict(position=0, a=0, b=1, ctc=6, full=-5, sum=-3)],
    )
    return parent, record


def test_intervals_partition_all_positions():
    for n in range(1, 32):
        for i in range(n):
            near, far = (check.intervals(n, i, p) for p in (0, 1))
            assert len(near) == len(far)
            for plan in (near, far):
                ids = [k for a, b in plan for k in range(a, b)]
                assert sorted(ids) == list(range(n))
                assert ids[i] == i
                if plan == far:
                    for k in {i - 1, i + 1} & set(ids):
                        assert ids[k] == k


def test_same_ink_and_label_permutation():
    image = Image.fromarray(np.tile(np.arange(90, dtype=np.uint8), (20, 1))).convert("RGB")
    centers = [(i + 0.5) / 9 for i in range(9)]
    views = check.prepare(image, centers, "abcdefghi", 4)
    assert [text for _, text in views] == ["abcdefghi", "cdabehifg", "bcadefhig"]
    for band, _ in views:
        a = np.asarray(band)
        assert (np.sort(a, axis=1) == np.asarray(image)).all()
        assert (a[:, 43:47] == np.asarray(image)[:, 43:47]).all()


def test_ineligible_and_invalid():
    image = Image.new("RGB", (80, 20))
    assert check.prepare(image, [0, 0.5, 1], "abc", 1) is None
    assert check.prepare(image, [0, 0.5, 0.5, 0.6, 1], "abcde", 0) is None
    with pytest.raises(ValueError):
        check.prepare(image, [0], "ab", 0)
    with pytest.raises(ValueError):
        check.intervals(2, 2, 0)
    parent, row = sample()
    assert check.changes(parent, row) == ([parent["pred"], row["pred"]], {0: (4, "戊")})
    assert not check.changes(dict(parent, at_limit=True), row)[1]
    assert not check.changes(parent, dict(row, route="fields"))[1]


def test_check_retains_original_margin_and_paths():
    _, row = sample()
    scores = check.thresholds(row, 0, dict(same=6, near=2, far=10), 1.5)
    assert scores == dict(original=1.5, same=1.5, near=-2.5, far=1.5, positive=2)
    row["regions"].append((5, 6, 5, 6))
    with pytest.raises(ValueError, match="Missing"):
        check.thresholds(row, 0, dict(same=6, near=2, far=10), 1.5)
    row["cover_edges"].append(dict(position=0, a=2, b=3, full=-4, ctc=6))
    scores = check.thresholds(row, 0, dict(same=6, near=2, far=10), 1.5)
    assert scores["near"] == -3.5 and scores["original"] == 0.5
    with pytest.raises(ValueError, match="Non-finite"):
        check.thresholds(row, 0, dict(same=6, near=float("nan"), far=10), 1.5)


def test_only_deletes_the_selected_bit(monkeypatch):
    parent, row = sample()
    mock = {"scores": {"0": {"near": 4, "far": 9, "same": 7}}}
    monkeypatch.setattr(check, "observe", lambda *args: mock)
    assert check.review(None, None, parent, row, 1.5) == parent["pred"]
    mock["scores"]["0"]["near"] = 7
    assert check.review(None, None, parent, row, 1.5) == row["pred"]
    mock["scores"]["0"] = {"reason": "path"}
    assert check.review(None, None, parent, row, 1.5) == row["pred"]
    mock["scores"].clear()
    assert check.review(None, None, parent, row, 1.5) == row["pred"]

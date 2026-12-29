import numpy as np
import pytest

from ocr_mech.interventions import hanzi_review, hanzi_vote
from ocr_mech.metrics import hanzi_cells, hanzi_trial


def test_unlabelled_character_grid():
    a = np.zeros((20, 104), np.uint8)
    assert not hanzi_cells.grid(a)
    for i in range(6):
        a[2:17, 5 + i * 16 : 19 + i * 16] = 255
    boxes = hanzi_cells.grid(a)
    assert len(boxes) == 6
    assert all(r - l == 16 and (t, b) == (2, 17) for l, t, r, b in boxes)
    assert len(set(hanzi_cells.alphabet())) == 6763
    f = hanzi_cells.features([hanzi_cells.glyph(a[:, 4:20])] * 2)
    assert np.isfinite(f).all() and np.array_equal(*f)


def test_hanzi_gap_and_vote_require_equal_lengths():
    reading = {
        "cells": [
            {"char": "间", "score": 0.82, "gap": 0.03, "box": [0, 2, 15, 17]},
            {"char": "目", "score": 0.82, "gap": 0.01, "box": [15, 2, 30, 17]},
        ]
    }
    assert [c["new"] for c in hanzi_review.candidates("问题", reading)] == ["间"]
    assert not hanzi_review.candidates("问", reading)
    assert not hanzi_review.candidates("问?", reading)
    assert hanzi_vote.select("问题", "间题", "间目") == "间题"
    assert hanzi_vote.select("问题", "间题", "间") == "问题"
    assert hanzi_vote.select("问题", "问题", "间目") == "问题"


def test_paired_hanzi_summary_counts_spoiled_normal():
    rows = []
    for form, gt in [("normal", "问题"), ("altered", "间题")]:
        page = {"sample_id": form, "form": form, "gt": gt, "face": "a", "size": 12, "group_id": "g"}
        rows.append((page, {"native": "问题", "new": "间题"}))
    result = [r for r in hanzi_trial.aggregate(rows, "m") if r["subset"] == "all"]
    assert result[1]["errors"] == result[1]["spoiled"] == result[1]["fixed"] == 1
    assert result[1]["both"] == 0
    with pytest.raises(ValueError):
        list(hanzi_trial.aggregate(rows[:1], "m"))

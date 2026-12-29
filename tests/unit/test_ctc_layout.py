from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

from ocr_mech.data.rule_layout import variants

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from probe_ctc_layout import center_rule, collapse, comparisons, describe, LAYOUT


def test_ctc_blank_is_removed_after_merging_repeated_labels():
    assert collapse([1, 1, 0, 1, 2, 2, 3, 0], ["", "|", "a", "b"]) == "||ab"


def test_center_stroke_exactly_reconstructs_both_backgrounds():
    base = variants([Image.new("RGB", (52, 52), "black")] * 12)
    v = {k: np.array(img, dtype=int) for k, img in center_rule(base).items()}
    a = v["plain"] - v["middle"]
    b = v["others"] - v["vertical"]
    np.testing.assert_array_equal(a, b)
    assert (a != 0).any(-1).sum() == 128
    assert np.flatnonzero((a != 0).any(axis=(0, 2))).tolist() == [387, 388]
    assert np.min(v["middle"][(a != 0).any(-1)]) == 65
    with pytest.raises(ValueError, match="geometry"):
        center_rule(dict(base, plain=base["vertical"]))


def test_middle_count_is_defined_for_empty_and_incomplete_reads():
    seven = "一二三四五六七"
    info = describe("一二|三四五六｜七||", seven)
    assert info["middle_mark"] == info["serial"] == 1
    assert info["edits"] == 4 and info["stripped_edits"] == 0
    assert describe("", seven)["middle_mark"] == 0
    assert describe("一二三四五六|", None)["middle_mark"] == 0
    assert "edits" not in describe(seven, None)
    assert describe("一二三四五|六七", None)["middle_mark"] == 0


def test_interaction_counts_changes_at_identical_locations():
    item = dict(plain=1, vertical=8, middle=2, others=5)
    data = [{k: {"marks": v} for k, v in item.items()}]
    design = {k: LAYOUT[k] for k in ("add_to_others", "add_alone", "interaction")}
    rows = {r["name"]: r for r in comparisons("hand", data, design)}
    assert rows["add_to_others"]["total"] == 3
    assert rows["add_alone"]["total"] == 1
    assert rows["interaction"]["total"] == 2

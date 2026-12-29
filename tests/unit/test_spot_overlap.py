from itertools import combinations
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from probe_spot_overlap import alternatives, best_subset, ceiling, geometry, proposals
from ocr_mech.adapters.region_ocr import parse_spots
from ocr_mech.metrics.behavior import distance


def box(text, left, right, y=500):
    return dict(text=text, left=left, right=right, y=y)


def test_alignment_prioritizes_center_but_returns_reading_order():
    boxes = [box("甲", 0, 400, 700), box("乙", 400, 700), box("下", 0, 1000, 730)]
    assert proposals(boxes) == dict(positive="甲乙下", one="乙", overlap="甲乙")
    assert proposals([box("外", 0, 300, 199), box("边", 350, 410, 800)])["overlap"] == ""


def test_half_shorter_projection_is_suppressed_and_ties_keep_model_order():
    assert proposals([box("a", 0, 60), box("b", 55, 65)])["overlap"] == "a"
    assert proposals([box("a", 0, 59), box("b", 55, 65)])["overlap"] == "ab"


def test_degenerate_x_is_rejected_before_selecting_a_segment():
    def quad(a, b):
        return "".join(f"<|LOC_{x}|><|LOC_500|>" for x in [a, b, b, a])

    raw = "甲，乙" + quad(25, 997) + "旁" + quad(9, 9)
    ans = dict(raw=raw, boxes=parse_spots(raw), pred="甲，乙旁", nearest="甲，乙旁", truncated=False)
    got, flags, boxes = alternatives("甲,乙", ans)
    assert len(boxes) == 2 and not flags["overlap"]
    assert got["overlap"] == "甲，乙" and got["overlap_width"] == "甲,乙"
    assert geometry(dict(ans, truncated=True)) == []
    assert proposals(geometry(dict(ans, truncated=True)))["overlap"] == ""
    with pytest.raises(ValueError, match="parse"):
        geometry(dict(ans, boxes=[]))


@pytest.mark.parametrize("gt", ["", "abcd", "bee", "b", "aa", "ccabc", "你好"])
def test_best_whole_boxes_matches_exhaustive_search(gt):
    for chunks in (["xx", "b", "c"], ["ab", "e", "cd", "bee", "aa"], ["", "好"], ["你", "们", "好"]):
        all_costs = [distance(gt, "".join(choice)) for length in range(1, len(chunks) + 1)
                     for choice in combinations(chunks, length)]
        assert best_subset(gt, iter(chunks)) == min(all_costs)
    assert best_subset(gt, []) is None
    assert best_subset("AB", ["ACB"]) == 1


def test_untouched_fallback_remains_available_when_no_box_can_answer():
    assert ceiling("字", "字", [box("abcd", 10, 40)])["best_edits"] == 0
    assert ceiling("字", "", [])["best_content"] == 1

def test_match_locked_roster_rejects_same_count_or_changed_labels():
    from probe_spot_overlap import matching_indices

    item = dict(sample_id="v", image="val.png", group_id="p", task="text", gt="alfa")
    unrelated = dict(item, sample_id="d", image="dev.png")
    assert matching_indices([unrelated, item], [item]) == [1]
    with pytest.raises(ValueError, match="Missing"):
        matching_indices([unrelated], [item])
    with pytest.raises(ValueError, match="Mismatched"):
        matching_indices([item], [dict(item, gt="beta")])

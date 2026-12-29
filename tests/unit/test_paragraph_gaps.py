from collections import Counter
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import benchmark_paragraph_gaps as bench
import read_paragraph_gaps as single


class Encoder:
    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        return list(text)

    def decode(self, ids, skip_special_tokens):
        assert skip_special_tokens
        return "".join(ids)


def test_different_cuts_have_identical_canvas_and_preserve_every_pixel_in_order():
    source = np.full((43, 129, 3), 255, np.uint8)
    source[1, 0] = 22
    for a, b in [(5, 17), (23, 35)]:
        for j in [9, 43, 88]:
            source[a:b, j:j+26] = [0, 24, 50]
            source[a:b, j+2:j+25:4] = [64, 32, 22]
    source[41, 128] = 132
    im = Image.fromarray(source)
    panels, info = single.transform(im)
    assert info["bands"] == 2 and info["segments"] == 6
    assert {p.size for p in panels.values()} == {(im.width+info["width"], im.height)}
    assert len({p.tobytes() for p in panels.values()}) == 3
    for row, *versions in zip(source, *map(np.asarray, panels.values()), strict=True):
        actual = row[(row != 255).any(1)]
        for variant in versions:
            assert np.array_equal(actual, variant[(variant != 255).any(1)])
    only, _ = single.transform(im, ("distributed",))
    assert only["distributed"].tobytes() == panels["distributed"].tobytes()


def test_shared_edges_and_blank_inputs():
    items = [dict(outside=[0, 10]), dict(outside=[10, 20])]
    assert list(single.layout(20, 6, items, "outside")) == [(0, 10, 3), (10, 20, 19)]
    assert not single.transform(Image.new("RGB", (60, 20), "white"))[0]
    with pytest.raises(ValueError):
        single.transform(Image.new("RGB", (60, 20), "white"), ["unknown"])


def test_only_touched_letter_changes_under_both_readings():
    raw = "All my paper.\n  A paper here."
    trial = "All my p o per  A pap er here"
    views = {"inside": trial, "distributed": trial.replace("p o ", "po ")}
    result = single.combine(raw, views, Encoder(), 80, "agree")
    assert result["pred"] == "All my poper.\n  A paper here."
    assert result["edits"] == [dict(start=7, end=12, old="paper", new="poper")]
    assert single.combine(raw, {"inside": trial}, Encoder(), 80, "agree")["pred"] == raw
    assert single.combine(raw, dict(views, distributed=raw), Encoder(), 80, "agree")["pred"] == raw
    assert single.combine(raw, views, Encoder(), len(raw), "agree")["refused"]


@pytest.mark.parametrize("trial", [
    "some paper here", "some pAper here", "some Paper here", "oops poper here",
    "some popor here", "some poper here some paper here", "some pa per1 here",
])
def test_refuse_unlocalized_or_non_letter_changes(trial):
    assert single.proposed("some paper here", trial) == []


def test_no_change_to_reordered_candidates_or_ambiguous_source():
    assert not single.proposed("here paper test here poper test", "here poper test")
    assert not single.proposed("here paper test, show model book", "show modal book here poper test")


def test_pilot_is_independent_of_annotation_and_stable_to_input_order():
    records = [dict(source="a", group_id=str(i//2), sample_id=str(i)) for i in range(10)]
    chosen = bench.pilot(records, 123, {"a": 3}, {"3"})
    assert [r["sample_id"] for r in chosen] == [
        r["sample_id"] for r in bench.pilot([dict(s, gt="x") for s in reversed(records)], 123, {"a": 3}, {"3"})
    ]
    assert max(Counter(r["group_id"] for r in chosen).values()) == 1
    assert "3" not in {r["sample_id"] for r in chosen}
    with pytest.raises(ValueError):
        bench.pilot(records, 123, {"a": 6}, set())

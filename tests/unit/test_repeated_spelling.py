from collections import Counter
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

from ocr_mech.metrics import repeated_spelling as metric
from ocr_mech.metrics.spelling_neighbors import token_id

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import probe_repeated_spelling as probe


WORDS = dict(O="paper", X="poper")
SAMPLE = dict(
    key="p", page="a", original="OX", span=dict(visible="poper.", prior="paper."),
    anchors=[[[token_id("the")], [token_id("is")]], [[], [token_id("by"), token_id("me")]]],
    count=1, peak=0, source="dev",
)
READS = {k: f"the {WORDS[k[0]]} is out. A {WORDS[k[1]]} by me" for k in metric.CASES}


def test_mixed_tracking_requires_both_assignments_and_both_locations():
    good = metric.indicators(SAMPLE, READS)
    assert good["track"] == good["all_four"] == good["exact_counts"] == good["stable_context"] == 1
    flip = metric.indicators(SAMPLE, dict(READS, OX=READS["XO"]))
    assert flip["two_words"] == flip["any_altered"] == 2
    assert flip["reversed"] == flip["no_assignment_change"] == 1 and not flip["track"]
    extra = metric.indicators(SAMPLE, dict(READS, XO=READS["XO"] + " paper"))
    assert extra["track"] and not extra["exact_counts"] and not extra["stable_context"]
    assert metric.indicators(dict(SAMPLE, original="XO"), READS) == good


@pytest.mark.parametrize("text", [
    "the poper is lost, paper by me, the paper is lost",
    "paper by me. the poper is out",
    "the poper is out. paper by you",
    "the poper is out. apaper by me",
    "the Poper is out. paper by me",
    "",
])
def test_ambiguous_reversed_missing_and_confusable_anchors(text):
    result = metric.indicators(SAMPLE, dict(READS, XO=text))
    assert result["unlocated"] == 1 and not result["track"]


def test_own_position_can_flip_if_only_other_word_changes():
    result = metric.indicators(SAMPLE, dict(READS, XO=READS["OO"]))
    assert result["rewrote"] == result["replaced_both"] == 1
    assert result["later_on_first_X_gain"] == result["later_on_first_X_O_to_X"] == 1
    assert not result["first_on_later_X_gain"]


def test_paired_tests_require_every_cell_and_page():
    trials = {case: {name: (pred if name == "checked" else READS["OO"])
                     for name in metric.READERS} for case, pred in READS.items()}
    rows, tests = metric.summarize("model", [SAMPLE], {"p": trials})
    assert len(rows) == 4*len(metric.READERS)
    assert all(t["net"] == int(t["metric"] == "track") for t in tests)
    assert all(t["p_holm"] == 1 for t in metric.adjust(tests, ["model"]))
    with pytest.raises(ValueError):
        metric.adjust(tests[:-1], ["model"])
    with pytest.raises(ValueError):
        metric.summarize("model", [SAMPLE, SAMPLE], {"p": trials})
    del trials["OO"]
    with pytest.raises(ValueError):
        metric.summarize("model", [SAMPLE], {"p": trials})


def test_swap_is_an_exact_permutation_and_factorial_edges_have_disjoint_support(tmp_path):
    a = np.full((12, 24, 3), 255, dtype=np.uint8)
    a[2:4, 3:8] = [120, 10, 200]
    a[8:10, 9:13] = 0
    a[10, 2] = 42
    source = Image.fromarray(a)
    rows = list(probe.crossed(source, [[3, 2], [9, 8]], [5, 2], "OX"))
    data = {k: np.asarray(im) for k, im, _, _ in rows}
    assert np.array_equal(a, data["OX"])
    assert Counter(map(tuple, a.reshape(-1, 3))) == Counter(map(tuple, data["XO"].reshape(-1, 3)))
    assert np.array_equal(data["XO"] != a, (data["OO"] != a) ^ (data["XX"] != a))
    path = probe.keep(source, tmp_path, False)
    assert path == probe.keep(source, tmp_path, True)
    Image.new("RGB", (1, 1)).save(path)
    with pytest.raises(ValueError):
        probe.keep(source, tmp_path, True)
    with pytest.raises(ValueError):
        list(probe.crossed(source, [[3, 2], [4, 2]], [5, 2], "XO"))
    a[3, 2] = 0
    with pytest.raises(ValueError):
        list(probe.crossed(Image.fromarray(a), [[3, 2], [9, 8]], [5, 2], "XO"))

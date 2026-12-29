from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from ocr_mech.metrics import letter_templates as letters
from ocr_mech.metrics.glyph_neighbors import Site

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import read_letter_templates as reader


G = dict(a=(44, -45, 0), s=(40, -45, 0), x=(50, -45, 0), o=(50, -46, 0), e=(44, -46, 0), c=(44, -46, 0),
         m=(78, -46, 0), n=(50, -46, 0), r=(33, -46, 0), i=(44, -70, -61, -46, 0),
         d=(50, -70, 0))


def test_word_width_has_to_improve_for_different_advance_and_x_height_is_required():
    assert letters.extent(G, "e", "o", 0)
    assert letters.extent(G, "n", "m", .28)
    assert not letters.extent(G, "n", "m", .12)
    assert not letters.extent(G, "m", "n", .28)
    assert not letters.extent(G, "c", "d", .06)
    assert not letters.extent(G, "e", "i", 0)
    assert not letters.extent(G, "r", "n", .17)


def test_each_condition_can_veto_independently_and_donor_tie_fails():
    e = dict(votes=2, others=3, extent=True, page_fit=.95, best=.95,
             runner_up=.90, same_page=.96, rival=.94)
    assert letters.keep(e, "templates")
    for change, ablation in [({"votes": 1}, "no_vote"), ({"extent": False}, "no_extent"),
                             ({"rival": .96}, "type_only"), ({"runner_up": .94}, "page_only")]:
        record = dict(e, **change)
        assert not letters.keep(record, "templates")
        assert letters.keep(record, ablation)
    assert letters.keep(dict(e, best=.89, runner_up=.8), "lower")
    assert not letters.keep(dict(e, best=.91, runner_up=.85), "higher")
    with pytest.raises(ValueError):
        letters.keep(e, "unknown")


def test_align_by_page_median_and_preserve_distinct_classes():
    samples = np.eye(3, dtype=np.float32)[:, None, :]
    bank = np.zeros((len(letters.SIZES), 26, 3))
    bank[0, :3] = np.diag([.5, .5, 1.])
    bank[1, :3] = np.diag([.7, .7, .1])
    bank[1, 4] = [0, 0, .97]
    scores, fit, pos = letters.align(samples, bank, [0, 1, 2])
    assert pos == 1 and fit[pos] == pytest.approx(.7) and scores[2, pos].argmax() == 4
    with pytest.raises(ValueError):
        letters.align(samples, bank, [0, 1])


def test_blank_samples_are_finite():
    p = Site(2, "see", "see", "e", 3.5, 10, (0, 1, 8, 11))
    blank = np.full((12, 16, 3), 255, dtype=np.uint8)
    windows = letters.sample(blank, [p], 12)
    assert windows.shape == (1, 9, 406)
    assert np.all(windows == 0.)
    with pytest.raises(ValueError):
        letters.sample(blank, [p], 0)


def test_support_excludes_another_copy_of_the_query_word():
    points = [
        Site(i, word, word, c, 3., 9, (b, 1, b+18, 10))
        for i, (word, c, b) in enumerate([
            ("seec", "e", 0), ("seec", "e", 0), ("seec", "s", 0),
            ("me", "e", 30), ("some", "s", 60), ("copy", "c", 90),
            ("seec", "c", 120),
        ])
    ]
    sim = np.eye(len(points))
    for i, j, s in [(1, 3, .97), (2, 4, .98), (0, 5, .96), (0, 6, .99)]:
        sim[i, j] = sim[j, i] = s
    scores = np.zeros((len(points), len(letters.SIZES), 26))
    scores[0, 1, 2] = .98
    def run():
        return letters.evidence(points, sim, scores, [.95]*len(letters.SIZES), 1, lambda s: 1.5,
                                G, 12, controls=True)
    item, = run()["templates"]
    assert item["reference"] == 5 and item["new"] == "c"
    sim[0, 5] = sim[5, 0] = .71
    outcome = run()
    assert outcome["templates"] == [] and outcome["type_only"][0]["index"] == 0


class Tokenizer:
    def encode(self, txt, add_special_tokens=False):
        return list(txt)

    def decode(self, ids, skip_special_tokens=True):
        return "".join(ids)


def test_earlier_edit_has_priority_and_refusal_preserves_it():
    a = dict(pred="cat", edits=[dict(index=0)])
    proposals = [dict(index=0, old="b", new="x"), dict(index=2, old="t", new="n")]
    out = reader.supplement("bat", a, proposals, Tokenizer(), 4)
    assert out["pred"] == "can" and out["edits"] == proposals[1:]
    assert reader.supplement("bat", a, proposals, Tokenizer(), 3) == dict(
        pred="cat", edits=[], refused=True)
    with pytest.raises(ValueError):
        reader.supplement("bat", dict(a, edits=[]), proposals, Tokenizer(), 4)


def test_review_measures_before_either_change_and_skips_unusable_text():
    calls = []
    def propose(image, raw, controls):
        calls.append(raw)
        return {"templates": [dict(index=2, old="t", new="n")]}
    bank = SimpleNamespace(propose=propose)
    im = Image.new("RGB", (32, 12))
    a = dict(pred="cat", edits=[dict(index=0)])
    assert reader.review(im, "bat", a, Tokenizer(), 5, bank)["templates"]["pred"] == "can"
    assert reader.review(im, "bat", a, Tokenizer(), 3, bank)["templates"]["pred"] == "cat"
    assert calls == ["bat"]

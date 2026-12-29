from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pytest
from PIL import Image, ImageDraw

from ocr_mech.metrics import glyph_neighbors as g

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import read_glyph_neighbors as app
import audit_glyph_neighbors as audit


class Text:
    @staticmethod
    def encode(value, **kwargs):
        return list(map(ord, value))

    @staticmethod
    def decode(ids, **kwargs):
        return "".join(map(chr, ids))


def fixed_width(text):
    return .5*len(text)


def test_order_preserving_alignment_with_gaps_matches_all_paths():
    rng = np.random.default_rng(473)
    for n, m in ((1, 3), (4, 3), (3, 5)):
        errors = rng.random((n, m))*6
        expected = min(
            (n+m-2*r)*1.25+sum(errors[i, j] for i, j in zip(a, b, strict=True))
            for r in range(min(n, m)+1)
            for a in combinations(range(n), r)
            for b in combinations(range(m), r)
        )
        score, pairs = g._match(errors)
        assert -score == pytest.approx(expected)
        assert -score == pytest.approx(1.25*(n+m-2*len(pairs))+sum(errors[i, j] for i, j in pairs))


def point(i, tok, char, rect):
    return g.Site(i, tok, tok, char, 5., 9, rect)


def fixture():
    # At position 1 the pixels are a c and the transcription says e. All words have
    # a second, easily matched 'a' that can be used to verify the alignment.
    values = []
    tokens = ["tend", "tend", "cent", "cent", "rice", "sent"]
    for j, word in enumerate(tokens):
        box = (j*24, 0, j*24+20, 10)
        char = "eeccce"[j]
        values.extend((point(2*j, word, char, box), point(2*j+1, word, "a", box)))
    sim = np.eye(12)
    sim[1::2, 1::2] = .98
    for j, x in zip((2, 4, 6, 8, 10), (1, .995, .999, .984, .88), strict=True):
        sim[0, j] = sim[j, 0] = x
    return values, sim


def test_different_contexts_are_required_for_both_references():
    values, sim = fixture()
    item, = g.evidence(values, sim, 10., fixed_width)
    assert item["references"] == [6, 8]
    assert app.allows(item, "peers")
    # Neither the same spelling nor a second instance of 'cent' can supply another vote.
    sim[0, 8] = sim[8, 0] = 0.
    item, = g.evidence(values, sim, 10., fixed_width)
    assert app.allows(item, "one") and not app.allows(item, "peers")
    assert item["references"] == [6, None]
    sim[1, 1::2] = sim[1::2, 1] = 0
    assert not g.evidence(values, sim, 10., fixed_width)


def test_width_guard_and_relocation_keep_the_substitution_budget():
    values, sim = fixture()
    item, = g.evidence(values, sim, 10., fixed_width)
    assert app.allows(item, "no_width") and not app.allows(dict(item, width_penalty=.13), "peers")
    assert not app.allows(dict(item, different=.998), "peers")
    moved = app.relocate([item], values)
    assert moved[0]["index"] == 2 and moved[0]["moved_from"] == 0
    assert app.apply("elephant", [item], Text(), 25)["pred"] == "clephant"
    assert app.apply("elephant", moved, Text(), 25)["pred"] == "elcphant"
    assert app.apply("elephant", [item], Text(), 8)["refused"]
    with pytest.raises(ValueError):
        app.apply("elephant", [item, item], Text(), 80)
    with pytest.raises(ValueError):
        app.apply("Elephant", [item], Text(), 80)
    with pytest.raises(ValueError):
        app.allows(item, "bad")


def test_pixels_are_borrowed_only_within_the_current_image():
    image = Image.new("RGB", (160, 18), "white")
    draw = ImageDraw.Draw(image)
    for i, token in enumerate(("acaa", "acac", "ccac", "eaaa", "aaaa")):
        for k, char in enumerate(token):
            x = i*31+4+k*6
            draw.line([(x+3, 4), (x, 4), (x, 12), (x+3, 12)], fill="black")
            if char in "ea":
                draw.line([(x, 8), (x+3, 8)], fill="black")
            if char == "a":
                draw.line([(x+3, 4), (x+3, 12)], fill="black")
    raw = "aeaa acac ccac eaaa aaaa"
    pixels = image.tobytes()
    item = app.verify(image, raw, Text(), 512, fixed_width, controls=True)
    assert item["sites"] == 20
    assert item["results"][app.PRIMARY]["pred"] == "acaa acac ccac eaaa aaaa"
    assert item["results"]["elsewhere"]["pred"] == "aeaa acac ccac caaa aaaa"
    assert image.tobytes() == pixels
    assert app.verify(image, raw, Text(), 20, fixed_width)["sites"] == 0
    empty = Image.new("RGB", image.size, "white")
    assert app.verify(empty, raw, Text(), 512, fixed_width)["results"]["peers"]["pred"] == raw


def test_crossed_aggregate_counts_reconstruct_single_characters():
    s = dict(visible="lctter", prior="letter", bbox_crop=[10, 0, 60, 15])
    item = dict(index=1, old="e", new="c", box=s["bbox_crop"])
    result = app.apply("letter", [item], Text(), 32)
    data = {"id": dict(before="letter", results={"peers": result})}
    row = audit.word_totals([dict(sample_id="id", spans=[s])], data, "peers")
    assert row["position"] == row["whole"] == row["gained"] == row["iou_half"] == 1
    assert row["lost"] == row["outside"] == 0

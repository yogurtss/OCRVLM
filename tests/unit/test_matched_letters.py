from pathlib import Path
import sys

import numpy as np
import pytest
from PIL import Image, ImageDraw

from ocr_mech.metrics.glyph_neighbors import Site

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import read_matched_letters as app
import audit_matched_letters as audit


def test_same_spelling_cannot_supply_alignment_votes():
    points = [Site(i, t, t, c, 5, 10, (i//4, 0, 20, 12))
              for i, (t, c) in enumerate((t, c) for t in ("test", "test", "rest") for c in t)]
    scores = np.eye(12)
    scores[:4, 4:8] = np.eye(4)
    edit = dict(index=1, box=[0, 0, 20, 12], old="e", new="c", best=.99, native=.90)
    record, = app.confirm(points, scores, [edit])
    assert record["supports"] == 0 and not app.keep(record, "matched")
    # A different spelling has s and t. A tie with another letter counts against alignment.
    scores[2, 10] = scores[3, 11] = scores[2, 11] = .97
    record, = app.confirm(points, scores, [edit])
    assert record["supports"] == 1 and record["other_letters"] == 3
    scores[2, 11] = 0
    record, = app.confirm(points, scores, [edit])
    assert record["supports"] == 2 and app.keep(record, "matched")
    assert not app.keep(dict(record, best=.990, native=.988), "matched")
    assert app.keep(dict(record, best=.990, native=.988), "majority")
    with pytest.raises(ValueError):
        app.confirm(points, scores, [dict(edit, old="r")])
    with pytest.raises(ValueError):
        app.confirm(points+points, np.eye(24), [edit])


def test_matching_cannot_use_the_disputed_letter_to_confirm_its_own_placement():
    pts = [Site(i, t, t, c, 5, 10, (i//2, 0, 40, 20))
           for i, (t, c) in enumerate([("ace", "c"), ("ace", "e"), ("ice", "c"), ("ice", "e")])]
    item = dict(index=0, box=[0, 0, 40, 20], old="c", new="e", best=.99, native=.94)
    scores = np.eye(4)
    scores[0, 2] = 1
    out, = app.confirm(pts, scores, [item])
    assert out["supports"] == 0 and app.keep(out, "margin") and not app.keep(out, "majority")
    with pytest.raises(ValueError):
        app.keep(out, "unknown")


class Codec:
    @staticmethod
    def encode(value, **kwargs):
        return list(value)

    @staticmethod
    def decode(seq, **kwargs):
        return "".join(seq)


def test_an_edit_has_to_replicate_without_supplied_target_metadata(tmp_path):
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
    path = tmp_path/"input.png"
    image.save(path)
    raw = "aeaa acac ccac eaaa aaaa"
    source = dict(original=raw, checked=raw)
    info = audit.run_pair(path, source, (Codec(), 512), lambda s: len(s)/2, rescore=False)
    for v in info.values():
        assert v["results"]["matched"]["pred"] == raw.replace("aeaa", "acaa")
        assert len(v["offers"]) == 1
    source = dict(original=info["original"], checked=info["checked"])
    other = audit.run_pair(path, source, (Codec(), 512), lambda s: len(s)/2, rescore=True)
    assert other == info
    source["checked"]["results"]["peers"]["pred"] = raw
    with pytest.raises(ValueError, match="replicate"):
        audit.run_pair(path, source, (Codec(), 512), lambda s: len(s)/2, rescore=True)

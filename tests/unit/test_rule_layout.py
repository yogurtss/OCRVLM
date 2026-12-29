import numpy as np
import pytest
from PIL import Image

from ocr_mech.data import rule_layout as design
from ocr_mech.metrics import rule_layout as metrics
from ocr_mech.tracing import rule_layout


def test_equal_ink_and_identical_cell_interiors():
    cells = [Image.new("RGB", (52, 52), (10 + i, 27, 9)) for i in range(12)]
    views = {k: np.asarray(v) for k, v in design.variants(cells).items()}
    assert set(views) == set(design.CONDITIONS)
    assert np.array_equal(views["vertical"], views["repeat"])
    assert not np.array_equal(views["vertical"], views["broken"])
    assert views["vertical"].sum() == views["broken"].sum()
    assert views["full"].sum() == views["broken_full"].sum()
    for i, cell in enumerate(cells):
        for page in views.values():
            assert np.array_equal(page[8:60, 10 + 64 * i:62 + 64 * i], np.asarray(cell))
    with pytest.raises(ValueError):
        design.variants(cells[1:])


def test_regular_cell_selection():
    white = [Image.new("RGB", (52, 52), "white")] * 12
    views = design.variants(white)
    line = "一二三四五六七八九十十一"
    text, edges = design.choose(views["full"], line + "。")
    assert text == line and len(edges) == 13
    assert design.choose(views["full"], line[1:]) is None
    assert design.choose(views["horizontal"], line) is None
    assert len(design.handwriting(views["vertical"], edges)) == 12


class Literal:
    def __init__(self):
        self.tok = self

    def encode(self, text):
        return [text]

    def decode(self, tokens):
        return "".join(tokens)


def test_separators_matched():
    cases, first, symbols = rule_layout.paths(Literal(), "一二三四")
    assert first == 1 and len(symbols) == 3
    a, b = cases["dots"], cases["bars"]
    assert a[::2] == b[::2] == cases["clean"] and len(a) == len(b) == 7
    with pytest.raises(ValueError):
        rule_layout.paths(Literal(), "太短")


def test_repeated_separators_and_paired_control():
    ref = "一二三四五六七八九十十一"
    seq = {}
    for name in design.CONDITIONS:
        text = "|".join(ref) if name == "vertical" else ref
        seq[name] = dict(pred=text, ids=list(text), truncated=False)
    item = dict(
        free=seq, order=list(seq), odds={"bars": [4] * 7, "dots": [2] * 7},
        shared_max=0, length_max=0.1,
    )
    score = metrics.score(item, ref)
    assert score["repeat"] and score["scores"]["vertical"]["serial"] == 1
    assert score["scores"]["vertical"]["stripped_edits"] == 0
    assert score["scores"]["vertical"]["edits"] == 11
    summary = {(v["name"], v["metric"]): v for v in metrics.summarize([score])}
    assert summary["v_by_h", "serial"]["mean"] == -1
    assert summary["full", "amplification"]["mean"] == 2
    assert "edits" not in metrics.score(item)["scores"]["plain"]
    del seq["full"]
    with pytest.raises(ValueError):
        metrics.score(item)

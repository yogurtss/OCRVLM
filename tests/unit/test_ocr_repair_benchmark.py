from pathlib import Path
import sys
from types import SimpleNamespace

from PIL import Image
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import benchmark_ocr_repair as suite


@pytest.mark.parametrize("kind", ["line", "word", "formula", "table"])
def test_repair_comparison_outside_paragraphs_uses_original_and_checked(kind):
    raw = dict(original="a", pred="b", pp6=3)
    pair = suite.review(None, kind, raw, None)
    one = suite.predictions({"a": raw}, {"a": pair}, "single")
    two = suite.predictions({"a": raw}, {"a": pair}, "combined")
    assert one["a"] == dict(original="a", spaced="b", pred="a", pp6=0)
    assert two["a"] == dict(original="a", spaced="b", pred="b", pp6=3)


@pytest.mark.parametrize("start,count", [("left", 1), ("right", 2)])
def test_identical_strings_can_share_the_pixel_check(tmp_path, start, count):
    path = tmp_path/"p.png"
    Image.new("RGB", (6, 6)).save(path)
    seen = []

    def look(im, text):
        seen.append(text)
        return dict(pred=text[::-1], source=text)

    raw = dict(original="left", pred=start, pp6=4)
    item = suite.review(path, "paragraph", raw, SimpleNamespace(review=look))
    assert len(seen) == count and item["single"]["pred"] == "tfel"
    assert item["combined"]["pred"] == start[::-1]
    if count == 2:
        with pytest.raises(ValueError):
            suite.predictions({"p": raw}, {"p": {"combined": item["single"]}}, "combined")


def test_inputs_must_match_exactly():
    with pytest.raises(ValueError):
        suite.predictions({"one": {}}, {"two": {}}, "single")
    with pytest.raises(ValueError):
        suite.predictions({}, {}, "merged")


def test_actual_blank_paragraph_is_left_alone():
    tok = SimpleNamespace(encode=lambda text, **k: [1, 3])
    checker = object.__new__(suite.Paragraph)
    checker.tok, checker.limit = tok, 1
    checker.templates = SimpleNamespace(geometry={}, advances=None)
    checker.engine = object.__new__(suite.app.rules.WordFit)
    rec = checker.review(Image.new("L", (80, 24), 255), "original")
    assert rec["pred"] == rec["source"] == rec["shaped"] == rec["templated"] == "original"
    assert not rec["word_proposals"] and not rec["edits"]


def test_all_comparisons_keep_the_checked_reference(monkeypatch):
    def summarize(groups, data, model, pairs):
        for scope in ["paragraph", "line"]:
            yield dict(scope=scope, method="checked", spaced=2, vs_spaced_delta=-.1)

    monkeypatch.setattr(suite.bench, "summarize", summarize)
    for mode in ("single", "combined"):
        a, b = suite.score({}, {}, "fake", None, mode)
        assert a["method"] == (suite.app.SINGLE if mode == "single" else suite.app.COMBINED)
        assert b["method"] == ("baseline" if mode == "single" else "checked")
        assert a["vs_checked_delta"] == -.1 and b["checked"] == 2

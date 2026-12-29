from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from ocr_mech.metrics import row_completion as metrics

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import probe_row_end as task
import row_end
import row_end_material as mat


LINES = "Alpha.....5\r\nBeta.....5\r\nGamma.....5\n"


def dummy(last):
    a = np.full((45, 110), 255, np.uint8)
    for i, end in enumerate((105, 103, last)):
        a[2+i*15:12+i*15, 1:end] = 0
    a[:, 4:72] = 255
    return Image.fromarray(a)


def test_protect_preserves_line_separators_abstains_on_full_and_ambiguous():
    raw = row_end.protect(dummy(78), LINES)
    assert raw["pred"] == raw["text_only"] == LINES.replace("Gamma.....5", "Gamma")
    assert row_end.protect(dummy(105), LINES)["pred"] == LINES
    assert row_end.protect(dummy(100), LINES)["pred"] == LINES
    for text in (LINES.replace("Beta.....5", "Beta"), LINES+"Fourth.....6",
                 LINES.replace(".....", "."), LINES.replace(".....", "Text"),
                 "Alpha......4\nBeta.....6", LINES.replace(".....5", "...6781")):
        assert row_end.protect(dummy(78), text)["pred"] == text
    assert row_end.bands(Image.new("L", (4, 5), 0)) == []


def test_synthetic_geometry_and_conservation():
    info, images = mat.synthetic("en", 3, "DejaVuSans.ttf")
    y = info["top"]
    original = np.asarray(images["five"])
    mirror = np.asarray(images["mirror"])
    assert not np.array_equal(original, mirror)
    assert np.array_equal(np.sort(original, axis=1), np.sort(mirror, axis=1))
    for name in mat.VIEWS:
        region = slice(y, None) if name in mat.VIEWS[:4] else slice(None, y)
        assert np.array_equal(original[region], np.asarray(images[name])[region])
    assert row_end.protect(images["five"], LINES)["pred"] != LINES
    assert row_end.protect(images["match"], LINES)["pred"] == LINES


def test_material_has_distinguishable_anchors():
    for lang in ("en", "zh"):
        for i in range(16):
            ids = [mat.label(lang, i, j)[-3:-1] for j in range(3)]
            assert len(set(ids)) == 3 and all(len(k) == 2 and k.isdecimal() for k in ids)


def test_history_has_same_last_word_and_same_count_front_control():
    tok = SimpleNamespace(decode=lambda ids, **kw: "".join(map(chr, ids)))
    ctx = SimpleNamespace(toks=None, tok=tok, eos=set(), encode=lambda s: list(map(ord, s)))
    a, dots, ids = task.histories(ctx, ["East", "West", "End (42)"])
    assert tok.decode(a["five"]) == "East.....5\nWest.....5\nEnd (42)"
    assert tok.decode(a["front"]) == ".....5East\n.....5West\nEnd (42)"
    assert tok.decode(a["none"]) == "East\nWest\nEnd (42)"
    assert sorted(a["front"]) == sorted(a["five"])
    assert ids["seven"] == ord("7") and tok.decode(dots) == "....."
    ctx.eos.add(ord("7"))
    with pytest.raises(ValueError):
        task.histories(ctx, ["a", "b", "c"])


@pytest.mark.parametrize("text,number,found,digit,correct", [
    ("Other (25)", "", 0, 0, 0), ("Last (42)....", "", 1, 0, 0),
    ("Last（ 42 ）", "", 1, 0, 1), ("Last (42).....5", "", 1, 1, 0),
    ("Last (42).....7", "7", 1, 1, 1), ("Last (42).....5", "7", 1, 1, 0),
])
def test_keep_failed_rows(text, number, found, digit, correct):
    r = metrics.outcome(text, "42", number)
    assert (r["found"], r["digit"], r["correct"]) == (found, digit, correct)


def test_crossed_visual_and_answer_effects_keep_signs():
    results = {}
    for s in mat.VIEWS:
        results[s] = {}
        for answer in ("none", "five", "seven", "front"):
            results[s][answer] = dict(
                continue_log_odds=3*(s == "five")-2*(answer == "five"),
                five_over_seven=4*(s == "five")+6*(answer == "five"),
            )
    record = metrics.contrasts(results)
    assert (record["visual"], record["history"], record["same_length"]) == (3, -2, -2)
    assert (record["digit_visual"], record["digit_history"]) == (4, 6)
    with pytest.raises(ValueError):
        metrics.adjust([])

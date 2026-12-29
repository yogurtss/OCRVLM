from types import SimpleNamespace

from PIL import Image
import pytest
import torch

from ocr_mech.interventions.tagged_lines import attach, extract, prefixes, tags
from ocr_mech.metrics.line_identifiers import (
    factors,
    first_read,
    pair_scores,
)
from ocr_mech.tracing.line_identifiers import splice


def test_codes_and_shared_prefix():
    assert tags("38") == ("[3]", "[8]")
    for digits in ("1", "0a", "11"):
        with pytest.raises(ValueError):
            tags(digits)
    ctx = SimpleNamespace(
        encode=lambda t: list(map(ord, t)),
        tok=SimpleNamespace(decode=lambda ids, **kw: "".join(map(chr, ids))),
    )
    assert prefixes(ctx, tags("47")) == [[91, 52, 93], [91, 55, 93]]
    with pytest.raises(ValueError, match="common query"):
        prefixes(ctx, ("4", "7"))
    assert extract(" X [7] YY [4] ZZ ", "[7]", tags("47"), supplied=False) == "YY"
    assert extract(" X [7] YY [4] ZZ ", "[7]", tags("47"), supplied=True) == "X"
    assert extract(" X [7] YY ", "[4]", tags("47"), supplied=False) == ""


def test_margin_leaves_every_body_pixel_intact():
    canvas = Image.new("RGB", (160, 152), "navy")
    font = "DejaVuSansMono-Bold.ttf"
    try:
        marked = attach(canvas, [40, 112], tags("47"), font)
    except OSError:
        pytest.skip("Local DejaVu Sans Mono not available")
    assert marked.crop((99, 0, 259, 152)).tobytes() == canvas.tobytes()
    flipped = attach(canvas, [40, 112], tags("74"), font)
    assert flipped.tobytes() != marked.tobytes()
    with pytest.raises(ValueError, match="clipped"):
        attach(canvas, [40, 43], tags("47"), font)


def test_splice_changes_only_requested_visual_slots():
    cache = torch.zeros(3, 8, 4)
    grid = torch.arange(1, 7).reshape(2, 3)
    cache[1, grid] = 1
    patches, delta = splice(cache, grid, 1)
    assert patches.shape == (5, 8, 4)
    assert patches[3, :, 0].tolist() == [0, 1, 0, 0, 1, 0, 0, 0]
    assert patches[4, :, 0].tolist() == [0, 0, 1, 1, 0, 1, 1, 0]
    assert delta["margin"] == pytest.approx(8**0.5)
    cache[1, 0] = 2
    with pytest.raises(ValueError, match="other embeddings"):
        splice(cache, grid, 2)


def test_crossing_cancels_order_preferences_and_distributes_effect():
    assert first_read("abcdef", "abcdef", "abcdef") == 0
    assert first_read("WXYZabcd", "abcdef", "WXYZ") == -1
    result = factors(dict(home=1, swapped=-1, unmarked=0, margin_swap=-1, body_swap=1))
    assert (result["total"], result["margin"], result["body"]) == (1, 1, 0)
    result = factors(dict(home=0.5, swapped=0.5, unmarked=0, margin_swap=0.5, body_swap=0.5))
    assert result["total"] == result["body"] + result["margin"] == 0


def test_counts_forced_prefix_and_visible_only_as_separate_controls():
    pair = [{"gt": "ABCD"}, {"gt": "EFGH"}]
    trial = {"trials": {}}

    def item(s):
        return dict(pred=s, truncated=False)

    for order, (a, b) in (("ab", ("ABCD", "EFGH")), ("ba", ("EFGH", "ABCD"))):
        good = [item(a + " [7]" + b), item(b)]
        rev = [item(b), item(a + " [4]" + b)]
        blank = item(a + "\n" + b)
        trial["trials"][order] = dict(
            native=dict(home=blank, swapped=blank, unmarked=blank),
            forced=dict(
                home=good, swapped=rev, margin_swap=rev, body_swap=good, unmarked=[blank, blank]
            ),
        )
    scores = pair_scores(trial, pair, tags("47"))
    assert scores["interaction", "total", "first"] == 1
    assert scores["balanced", "prefix_cut", "switch"] == 1
    assert scores["balanced", "prefix", "switch"] == 0
    assert scores["balanced", "prefix", "first_switch"] == 1
    assert scores["balanced", "scan", "switch"] == 0
    assert scores["balanced", "opposite", "wrong"] == 1

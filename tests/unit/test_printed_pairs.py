from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageFont
import pytest

from ocr_mech.metrics import printed_pairs as q


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import probe_printed_pairs as probe


ROW = dict(lines=["The bus {} arrived early.", "We sat near the window.", "Two lamps lit the street."],
           normal="driver", altered="driwer")


def text(k):
    return "\n".join(ROW["lines"]).format(ROW[k])


def test_anchor_scoring_rejects_substrings_and_repeated_context():
    assert q.target("See bus driver arrived.", ("bus", "arrived")) == "driver"
    assert q.target("bus driver arrived bus driwer arrived", ("bus", "arrived")) is None
    assert q.target("bus driver", ("bus", "arrived")) is None
    missing = q.indicators(ROW, dict(normal=text("normal"), altered="driwer"))
    assert missing["no_anchor"] and missing["other"] and not missing["track"]


def test_both_images_are_needed_and_reverse_order_is_wrong():
    both = {k: text(k) for k in q.FORMS}
    ok = q.indicators(ROW, both)
    assert ok["track"] == ok["perfect"] == 1 and ok["edits"] == 0
    err = q.indicators(ROW, dict(zip(q.FORMS, reversed(list(both.values())))))
    assert err["reverse"] == 1 and not err["other"] and err["edits"] == 2
    with pytest.raises(ValueError):
        q.indicators(ROW, {"normal": "driver"})


def test_fixed_text_scores_at_most_one_of_two_targets():
    counts = q.indicators(ROW, {k: text("normal") for k in q.FORMS})
    assert counts["both_normal"] and counts["identical"]
    assert not counts["track"] and counts["edits_altered"] == 1
    assert counts["edits_normal"] == 0 and counts["edits"] == 1


@pytest.mark.parametrize("item", [dict(ROW, altered="driwcr"), dict(ROW, altered="driver"),
                                   dict(ROW, altered="driwr"), dict(ROW, lines=["{} a", "c", "e"]),
                                   dict(ROW, lines=["foo", "a {} b", "driver"])])
def test_record_validation(item):
    with pytest.raises(ValueError):
        q.validate(item)


def test_gray_and_color_are_matched():
    pixels = np.random.default_rng(42).integers(256, size=(q.SCALE*9, q.SCALE*17), dtype=np.uint8)
    color = np.asarray(q.raster(Image.fromarray(pixels), True))
    gray = np.asarray(q.raster(Image.fromarray(pixels), False))
    assert color.shape == (9, 17, 3)
    assert np.all(gray == np.rint(color.mean(2))[:, :, None])
    with pytest.raises(ValueError):
        q.raster(Image.new("L", (10, 10)), False)


def test_pair_rendering_only_changes_target_window():
    font = ImageFont.load_default(size=14*q.SCALE)
    images, (x, y, right, bottom), n = q.render(ROW, font, "gray14")
    mask = np.asarray(images["normal"]) != np.asarray(images["altered"])
    assert n and mask.sum() == mask[y:bottom, x:right].sum() == n*3


def test_exchange_is_blocked_by_passage():
    plus = dict(raw=dict(track=0), word_fit=dict(track=1))
    minus = dict(raw=dict(track=1), word_fit=dict(track=0))
    t = q.group_effect([(1, plus), (1, minus), (2, plus), (2, plus)], "track")
    assert t == dict(metric="track", groups=2, wins=1, losses=0, net=2, exact=1)


def test_complete_panel_includes_unknown_fonts_and_rejects_missing_arms():
    samples = [
        dict(page=0, record=ROW, face=f, render=size, id=f+size)
        for f in ("times.ttf", "another.ttf") for size in q.RENDER
    ]
    outputs = {s["id"]: {k: dict.fromkeys(q.TASKS, text(k)) for k in q.FORMS} for s in samples}
    panels, tests = q.summarize(samples, outputs, "toy")
    result = next(t for t in panels if t["font"] == "other" and t["render"] == "all")
    assert result["pairs"] == 3 and result["track"] == 3
    assert len(tests) == 4 and all(t["groups"] == 1 for t in tests)
    del outputs[samples[0]["id"]]["altered"]["shape"]
    with pytest.raises(ValueError):
        q.summarize(samples, outputs, "toy")


def test_live_reader_must_be_single_pass():
    class Reader:
        def read(self, path):
            return dict(method="word_fit_single", pp6_configured=False, pp6_forwards=1)
    with pytest.raises(ValueError):
        probe.generate(Reader(), "unused")

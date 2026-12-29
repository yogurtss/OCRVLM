from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from ocr_mech.metrics import word_fit as fit
from ocr_mech.metrics.glyph_neighbors import Site

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import read_ocr_repair as app


def proposal(gain=.01, best=.95, width=.003, pos=-.02, peer=False):
    word = dict(gain=gain, best=best, width_gain=width, position_gain=pos)
    return dict(word=word, mirror=dict(word, gain=-gain), peer=peer, box=[0, 1, 8, 11],
                old="e", new="c", index=4)


def test_original_alignment_is_chosen_before_comparing_letters():
    x = np.zeros((len(fit.WIDTH_OFFSETS), len(fit.SHIFTS)))
    y = x.copy()
    x[1, 2], y[1, 2], y[1, 3], y[2, 3] = .89, .8, .90, .91
    q = fit.contrast(x, y)
    assert q == pytest.approx(dict(prior=.89, best=.91, gain=.02, width_gain=.01, position_gain=-.09))
    with pytest.raises(ValueError):
        fit.contrast(x, y[:-1])
    y[1, 2] = np.nan
    with pytest.raises(ValueError):
        fit.contrast(x, y)


def test_gain_is_mandatory_and_two_sources_of_support_are_distinct():
    assert fit.keep(proposal(), fit.MAIN)
    assert not fit.keep(proposal(), "mirror")
    assert not fit.keep(proposal(), "fixed_position")
    assert not fit.keep(proposal(), "require_page")
    for item in [proposal(width=0), proposal(best=.89999)]:
        assert not fit.keep(item, fit.MAIN)
        assert fit.keep(item, "any_gain")
        assert fit.keep(dict(item, peer=True), fit.MAIN)
        assert not fit.keep(dict(item, peer=True), "word_only")
    assert fit.keep(proposal(width=0), "free_width")
    assert fit.keep(proposal(best=.90), fit.MAIN)
    assert not fit.keep(proposal(gain=0, peer=True), fit.MAIN)
    with pytest.raises(ValueError):
        fit.select([], "free")


def test_one_per_box_ambiguous_maxima_abstain_and_other_boxes_are_unchanged():
    a, b = proposal(), dict(proposal(.03), index=5)
    c = dict(a, index=1, box=[0, 0, 8, 1])
    assert fit.select([a, b, c], fit.MAIN) == [c, b]
    assert fit.select([a, dict(a, index=6), c], fit.MAIN) == [c]


def test_blank_samples_produce_no_gain():
    mask = np.ones((32, 32), dtype=np.float32)
    ink = np.zeros((4, 6), dtype=np.float32)
    scores = fit.fit(ink, (mask, 15, 10, 12), 12, 2, 4)
    assert not scores.any()
    for bad in (ink[:, :5], ink[:, :3], ink[0]):
        with pytest.raises(ValueError):
            fit.fit(bad, (mask, 15, 10, 12), 12, 2, 4)


def test_repeated_word_index_uses_current_position_and_locks_shape_edits(monkeypatch):
    engine = object.__new__(fit.WordFit)
    engine.font = engine.advance = None
    site = Site(7, "seee.", "seee", "e", 3, 4, (0, 1, 8, 11))
    monkeypatch.setattr(fit.glyphs, "sites", lambda *a: ([site], 12))
    draws = []
    monkeypatch.setattr(fit, "raster", lambda f, s: draws.append(s) or s)
    monkeypatch.setattr(fit, "fit", lambda a, s, *b: np.full((5, 7), .95 if "c" in s else .9))
    e = dict(index=7, old="e", new="c", box=list(site.rect), size=4)
    opts = dict(templates=dict(edits=[]), type_only=dict(edits=[e]))
    im = Image.new("L", (12, 12))
    note, = engine.observe(im, "seee seee.", "seee soee.", opts)
    assert draws == ["soee.", "soce."] and not note["peer"]
    with pytest.raises(ValueError):
        engine.observe(im, "seee seee.", "seee sooe.", opts)
    with pytest.raises(ValueError):
        engine.observe(im, "seee seee.", "seee seee", opts)


def test_batch_refusal_keeps_shape_output():
    fake = SimpleNamespace(observe=lambda *a, **k: [proposal()])
    tok = SimpleNamespace(encode=lambda *a, **k: [1], decode=lambda *a, **k: "different")
    notes, results = app.decide(None, "three", "three", {}, tok, 15, fake)
    assert notes and results[fit.MAIN] == dict(pred="three", edits=[], refused=True)


@pytest.mark.parametrize("scope", ["line", "word", "formula", "table"])
@pytest.mark.parametrize("single", [True, False])
def test_nonparagraph_dispatch_does_not_require_a_font(monkeypatch, scope, single):
    def ctor(*args):
        item = dict(pp6_configured=False, pp6_forwards=0, pred="as seen", args=args)
        return SimpleNamespace(read=lambda path: item)
    monkeypatch.setattr(app.match.prior, "FrozenReader", ctor)
    monkeypatch.setattr(app, "CheckedReader", ctor)
    reader = app.RepairReader({}, "ovis", scope, "cpu", single=single)
    row = reader.read("unused")
    assert row["pred"] == "as seen" and "word_edits" not in row
    assert ("baseline" in row["args"]) == single

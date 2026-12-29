from pathlib import Path
import sys

import numpy as np
from PIL import ImageFont
import pytest

from ocr_mech.metrics import registered_edit as q

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import read_registered as app


def proposal(**changes):
    fields = dict(start=2, token="better", index=3, old="e", new="c", box=[5, 0, 38, 12],
                  height=True, page=.96, context=.98, local=.95, current=.85, own=.88,
                  support=.97, advance=0., saved=0., competitor=0.,
                  fit=dict(best=.96, gain=.08, projection=.73, common=.62, width_gain=.06))
    return dict(fields, **changes)


def test_scoring_views_match_original_and_signed_evidence_reverses():
    font = ImageFont.load_default(size=120)
    anchors = [q.word_fit.raster(font, spelling) for spelling in ("better", "bctter")]
    a, b = [q.views(z, 13., 10, 4, (14, 111)) for z in anchors]
    target = b[6]
    for stencil, views in zip(anchors, (a, b), strict=True):
        scores = q.word_fit.fit(target.reshape(14, -1), stencil, 13., 10, 4)
        np.testing.assert_allclose(scores.ravel(), views @ target, atol=1e-6)
    v = q.contrast(target, a, b)
    rev = q.contrast(target, b, a)
    assert v["best"] == pytest.approx(1., abs=2e-6)
    assert v["gain"] > 0 and .99 < v["projection"] <= 1.
    for name in ("gain", "projection", "common"):
        assert v[name] == pytest.approx(-rev[name], abs=1e-6)
    assert q.contrast(target, a, a)["projection"] == 0.


def test_midpoint_has_zero_evidence_and_invalid_inputs_fail():
    a, b = [np.tile(row, (35, 1)) for row in np.eye(2)]
    values = q.contrast(np.ones(2)/np.sqrt(2), a, b)
    assert values["projection"] == values["common"] == 0.
    with pytest.raises(ValueError):
        q.contrast(np.zeros(2), a, b[:-1])
    with pytest.raises(ValueError):
        q.contrast(np.full(2, np.nan), a, b)
    with pytest.raises(ValueError):
        q.views((np.ones((30, 30)), 12, 8, 16), 10, 8, 4, (13, 5))


def test_alternative_registration_preserves_earlier_word_and_rejects_near_ties():
    x = proposal()
    text = "a better result"
    y = proposal(index=6, fit={**x["fit"], "gain":.079})
    assert len(q.select([x], text, text)) == 1
    assert not q.select([x], text, "a betcer result")
    assert not q.select([x, y], text, text)
    assert q.select([x, y], text, text, "best")[0]["index"] == 3
    with pytest.raises(ValueError):
        q.select([x], "a sister result", text)
    with pytest.raises(ValueError):
        q.select([x], text, text+" ")


def test_specific_competing_hypotheses_are_vetoes():
    x = proposal(advance=.2, saved=.2, competitor=.98)
    assert not q.accept(x, q.MAIN) and q.accept(x, "no_alternative")
    old = proposal(own=.98)
    assert not q.accept(old, q.MAIN) and q.accept(old, "no_neighbors")
    low = proposal(fit={**x["fit"], "projection":.3})
    assert not q.accept(low, q.MAIN) and q.accept(low, "no_projection")
    assert q.accept(proposal(local=.89, current=.90), q.MAIN)
    assert not q.accept(proposal(local=.89, current=.90, support=.6), q.MAIN)


class Tokenizer:
    def encode(self, text, **kw):
        return list(map(ord, text))

    def decode(self, ids, **kw):
        return "".join(map(chr, ids))


def test_standalone_budget_and_locked_previous_result():
    text, earlier = "a better result", "a betcer result"
    obs = dict(initial=[], registered=[proposal()], layout={})
    out = app.review(text, earlier, obs, Tokenizer(), 16, q.METHODS)["results"]
    assert out[q.ALONE]["pred"] == "a bctter result"
    assert out[q.MAIN]["pred"] == earlier
    small = app.review(text, earlier, obs, Tokenizer(), 15, q.METHODS)["results"]
    assert small[q.ALONE]["pred"] == text
    assert small[q.MAIN]["pred"] == earlier
    with pytest.raises(ValueError):
        q.Registered([])

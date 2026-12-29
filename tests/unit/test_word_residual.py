import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFont
import pytest

from ocr_mech.metrics import word_residual as residual

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import read_word_residual as app


def observations():
    rng = np.random.default_rng(16)
    source = rng.uniform(.1, 1., (6, 30))
    target = source.copy()
    target[:, 6:12] = 1.1-target[:, 6:12]
    return source.shape, *(x.ravel()/np.linalg.norm(x) for x in (source, target))


def test_old_new_midpoint_and_reversed_evidence():
    shape, a, b = observations()
    for y, expected in [(a, -1), (b, 1), ((a+b)/2, 0)]:
        result = residual.projection(y, a, b, shape)
        reverse = residual.projection(y, b, a, shape)
        assert result["beta"] == pytest.approx(expected, abs=1e-3)
        assert reverse["beta"] == pytest.approx(-result["beta"])
        assert result["rank"] == reverse["rank"] == 9
        assert reverse["columns"] == pytest.approx(result["columns"])
        assert residual.strong(result, "all") is (expected == 1)
    empty = residual.projection(b, a, a, shape)
    assert empty["energy"] == 0 and not residual.strong(empty, "none")


def test_removing_nuisance_columns_removes_their_effect_on_the_reading():
    shape, a, b = observations()
    m = ((a+b)/2).reshape(shape)
    y, x = np.indices(shape)
    sy, sx = np.gradient(m)
    noise = m**2+sx+sy*y+np.hypot(sx, sy)-sx*x
    truth = .4*a+.6*b
    left = residual.projection(truth, a, b, shape)
    right = residual.projection(truth+.05*noise.ravel(), a, b, shape)
    for k in ("beta", "signal", "pixels", "rows", "columns"):
        assert left[k] == pytest.approx(right[k], abs=1e-10)
    raw = residual.projection(truth, a, b, shape, "none")
    v = b-a
    assert raw["beta"] == pytest.approx((2*truth-a-b)@v/(v@v+2e-5))


def test_spread_uses_channels_within_a_pixel_and_keeps_column_samples_separate():
    shape, a, b = observations()
    mid = (a+b)/2
    half = (b-a)/2
    test = residual.projection(a, a, b, shape, "none")
    terms = (half*(a-mid-test["beta"]*half)).reshape(shape)
    columns = [sum(terms[:, j]) for j in range(shape[1])]
    pixels = [sum(row[j:j+3]) for row in terms for j in range(0, shape[1], 3)]
    assert np.linalg.norm(pixels) == pytest.approx(test["pixels"])
    assert np.linalg.norm(columns) == pytest.approx(test["columns"])
    sample = dict(beta=.8, energy=.25, signal=.2, pixels=.19, rows=.2, columns=.19)
    assert residual.strong(sample, "pixels") and not residual.strong(sample, "all")
    assert not residual.strong(dict(sample, beta=1/3), "none")


@pytest.mark.parametrize("bad", ["model", "channels", "nan", "shape"])
def test_invalid_projection_inputs_fail_closed(bad):
    shape, a, b = observations()
    if bad == "nan":
        b[0] = np.nan
    if bad == "shape":
        a = a[:-1]
    with pytest.raises(ValueError):
        residual.projection(b, a, b, (9, 20) if bad == "channels" else shape,
                            "unknown" if bad == "model" else "appearance")


def test_no_implicit_runner_up_and_no_duplicate_or_missing_checks():
    edit = dict(index=5, old="f", new="r", box=[0, 0, 30, 10])
    weak = dict(index=5, new="r", tests={"main": dict(beta=0.)})
    other = dict(index=5, new="d", tests={"main": dict(beta=1., energy=1., signal=1.,
                                                        rows=0., columns=0., pixels=0.)})
    assert not residual.select({}, [weak, other], "a leaf", "a leaf", [edit])
    with pytest.raises(ValueError, match="Missing or duplicate"):
        residual.select({}, [other], "a leaf", "a leaf", [edit])
    with pytest.raises(ValueError, match="Missing or duplicate"):
        residual.select({}, [weak, weak], "a leaf", "a leaf", [edit])


def test_consistent_reprojection_and_displaced_crop():
    font = ImageFont.load_default(size=120)
    bank = [residual.word_fit.raster(font, t) for t in ("paper", "poper")]
    a, b = [residual.prior.views(matrix, 15, 12, 4, (16, 120)) for matrix in bank]
    ink = b[7].reshape(16, 120)
    scores = residual.prior.contrast(ink.ravel(), a, b)
    tests = residual.verify_change(ink, a, b, scores, True)
    assert tests["none"]["beta"] == pytest.approx(scores["projection"], abs=2e-4)
    assert residual.strong(tests["main"], "all")
    with pytest.raises(ValueError, match="observation changed"):
        residual.verify_change(ink[::-1], a, b, scores, False)


def test_refused_word_cannot_be_resurrected_and_empty_crop_has_no_proposals():
    refused = dict(pred="old", refused=True, edits=[])
    assert app.decide("old", "old", refused, {}, [], None, 12, ("residual",)) == {"residual": refused}
    img = Image.new("RGB", (40, 12), "white")
    assert not residual.observe(img, {"layout": None}, None)
    assert not residual.observe(img, {"layout": True, "registered": []}, None)

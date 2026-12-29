import numpy as np
from PIL import Image
import pytest

from ocr_mech.metrics import periodic_noise as study


def pattern(h=95, w=144):
    y, x = np.mgrid[:h, :w]
    lum = 160+23*np.cos(2*np.pi*(31*x/w-5*y/h))
    lum[14:19, 20:40] -= 7.
    return Image.fromarray(np.rint(lum).astype(np.uint8)).convert("RGB")


@pytest.mark.parametrize("h,w", [(95, 144), (94, 147), (95, 145), (96, 144)])
def test_symmetric_gains_and_equal_spectral_displacement(h, w):
    img = pattern(h, w)
    d = study.find(img)
    assert d.active and d.pairs and d.peaks[5, w-31]
    g = study.notch(d.peaks)
    assert np.allclose(study.opposite(g), g) and g[0, 0] == 0
    assert g[5, w-31] == 1
    p = abs(np.fft.fft2(np.asarray(img.convert("L"))))**2
    rotation, blur = study.controls(g, p)
    assert np.allclose(abs(rotation), 1)
    assert 0 <= blur.min() < 1 and blur.max() == 1
    for a in (rotation, blur):
        assert np.allclose(a.conj(), study.opposite(a))
        assert np.isclose((p*abs(1-a)**2).sum(), (p*g*g).sum(), rtol=1e-7)


def test_unchanged_if_too_small_too_contrasty_or_unevenly_blank():
    dark = Image.new("RGB", (200, 100), "black")
    stripe = Image.fromarray((np.indices((70, 92))[1] % 2 * 255).astype(np.uint8))
    for img in (pattern(62, 140), dark, stripe):
        assert not study.find(img).active
        assert not study.render(img)[0]


def test_notch_reduces_amplitude_and_sham_retains_it():
    img = pattern()
    v, log = study.render(img)
    assert tuple(v) == study.MODES
    assert v["raw"].tobytes() == img.tobytes()
    targets = np.array([log["transformations"][k]["before"] for k in study.MATCHED])
    assert targets.min() > 0 and np.allclose(targets, targets[0], rtol=1e-7)
    for k in study.MODES:
        single, note = study.render(img, (k,))
        assert single[k].tobytes() == v[k].tobytes()
        assert note["transformations"][k] == log["transformations"][k]
        assert single[k].size == img.size
    assert np.std(v[study.MAIN]) < .05*np.std(v["contrast"])
    assert np.std(v["phase"]) > .90*np.std(v["contrast"])


def test_reject_bad_mask_or_spectral_energy():
    broken = np.zeros((83, 96), dtype=bool)
    broken[3, 7] = True
    with pytest.raises(ValueError):
        study.notch(broken)
    with pytest.raises(ValueError):
        study.controls(np.ones_like(broken), np.ones_like(broken))
    with pytest.raises(ValueError):
        study.controls(broken, np.full_like(broken, -1., dtype=float))
    with pytest.raises(ValueError):
        study.render(pattern(), ["raw", "raw"])

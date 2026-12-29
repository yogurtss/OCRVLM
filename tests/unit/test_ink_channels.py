import numpy as np
import pytest

from ocr_mech.metrics.ink_channels import VIEWS, orientation, transform


def test_neutral_at_every_representable_intensity():
    levels = np.arange(3*255+1)
    pixels = np.clip(levels[:, None]-np.arange(3)*255, 0, 255).astype(np.uint8)[None]
    result = transform(pixels, "neutral")
    np.testing.assert_array_equal(result.sum(2)[0], levels)
    np.testing.assert_array_equal(result[..., 0], result[..., 2])
    assert np.ptp(result, axis=2).max() == 1
    assert orientation(result) == 0


def test_reversal_preserves_layout_and_ink():
    p = np.random.default_rng(12).integers(256, size=(7, 45, 3), dtype=np.uint8)
    snapshot = p.copy()
    for name in VIEWS:
        q = transform(p, name)
        np.testing.assert_array_equal(p.mean(2), q.mean(2))
        if name != "neutral":
            np.testing.assert_array_equal(np.sort(q, axis=-1), np.sort(p, axis=-1))
            np.testing.assert_array_equal(transform(q, name), p)
    np.testing.assert_array_equal(p, snapshot)
    np.testing.assert_array_equal(transform(p, "alternate")[::2], p[::2])
    np.testing.assert_array_equal(transform(p, "alternate")[1::2], p[1::2, :, ::-1])
    assert orientation(transform(p, "reverse")) == -orientation(p)


def test_orientation_uses_pixel_on_right():
    v = np.array([[[0, 0, 0], [0, 1, 2], [0, 0, 0]]], dtype=np.uint8)
    assert orientation(v) == pytest.approx(1/2**.5)
    assert orientation(v[:, :1]) == 0
    for p in (v.astype(float), v[..., :2], v[:, :0]):
        with pytest.raises(ValueError):
            transform(p, "rgb")
    with pytest.raises(ValueError):
        transform(v, "green")

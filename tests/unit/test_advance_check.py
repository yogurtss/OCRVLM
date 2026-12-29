import numpy as np
from PIL import Image, ImageFont
import pytest

from ocr_mech.metrics import advance_check as rule


def test_resampling_never_moves_the_flanks_relative_to_their_own_edge():
    array = np.arange(28, dtype=float).reshape(4, 7)
    same = rule.stretch(array, 1, 4, 3)
    assert np.array_equal(same, array)
    for width in (1, 2, 6):
        out = rule.stretch(array, 1, 4, width)
        assert out.shape == (4, 4+width)
        np.testing.assert_equal(out[:, :1], array[:, :1])
        np.testing.assert_equal(out[:, -3:], array[:, -3:])
        assert (np.diff(out, axis=1) >= 0).all()
    with pytest.raises(ValueError):
        rule.stretch(array, 3, 5, 0)
    with pytest.raises(ValueError):
        rule.stretch(array, -1, 5, 2)


def test_unchanged_advance_reproduces_word_raster():
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 120)
    except OSError:
        pytest.skip("System FreeType cannot find DejaVu Sans")
    a = rule.word_fit.raster(font, "runner")
    b = rule.warped(font, "runner", 2, "n")
    np.testing.assert_array_equal(a[0], b[0])
    assert a[1:] == b[1:]
    larger = rule.warped(font, "runner", 2, "m")
    assert larger[3] > b[3]
    with pytest.raises(ValueError):
        rule.warped(font, "runner", 10, "m")


def test_rivals_include_interior_and_trailing_hyphens():
    more = rule.rivals("well", True)
    assert "well-" in more["dash"] and "we-ll" in more["dash"]
    assert "iwell" in more["thin"] and "weill" in more["thin"]
    assert rule.rivals("well", False) == {"remove": ["ell", "wel", "wll"]}
    with pytest.raises(ValueError):
        rule.rivals("x"*48, True)


def note(**extra):
    fit = dict(best=.96, gain=.15, width_gain=.07)
    return {**dict(index=2, box=[1, 2, 15, 16], old="n", new="m",
                   rank=2, saved=.16, current=.96, local=.95, word=fit, shift=fit,
                   shape=dict(fit, gain=.01), competing=dict(dash=.86, thin=.93)), **extra}


def test_a_missing_character_can_block_a_single_letter_change_but_cannot_add_text():
    item = note()
    assert rule.select([item]) == [item]
    for name in ("first_choice", "large", "shape", "beats_stretch"):
        assert not rule.select([item], name)
    for other in (dict(dash=.96, thin=.91), dict(remove=.99)):
        proposal = note(competing=other)
        assert rule.select([proposal]) == []
        assert rule.select([proposal], "no_alternative") == [proposal]
    weak = note(competing=dict(dash=.85, thin=.99))
    assert not rule.select([weak])
    assert rule.select([weak], "dash") == [weak]
    with pytest.raises(ValueError):
        rule.select([note(competing={})])


def test_at_most_one_change_per_word_and_no_tie_breaking_by_candidate_order():
    x, y = note(), note(index=6)
    z = note(index=9, box=[17, 2, 42, 16])
    for order in ([x, y, z], [z, y, x]):
        assert rule.select(order) == [z]
    y["word"]["best"] += .002
    assert rule.select([x, z, y]) == [y, z]
    with pytest.raises(ValueError):
        rule.select([], "unknown")
    with pytest.raises(ValueError):
        rule.observe(Image.new("RGB", (4, 4)), "ab", "abd", None, None)

import numpy as np
from PIL import Image
import pytest

from ocr_mech.metrics import font_check as study


def test_strongest_explanation_can_disagree_with_majority():
    v = dict(face=0, scores=[[.81, .90], [.80, .95], [.91, .93], [.98, .92]])
    assert not study.accept(v)
    assert study.accept(v, "vote") and study.accept(v, "first_two") and study.accept(v, "invert")
    assert study.accept(dict(face=0, scores=[[.93, .93]]*4))
    assert study.accept(dict(face=0, scores=[[.91, .93]]*4))


def test_weak_renderings_have_a_separate_policy():
    for v in ({}, dict(face=0, scores=[[.89, .82], [.899, .82], [.86, .81], [.85, .75]])):
        assert study.accept(v)
        assert not study.accept(v, "strict")
    other = dict(face=0, scores=[[.84, .88], [.90, .87], [.81, .86], [.80, .82]])
    assert not study.accept(other)
    assert study.accept(other, "high")
    other["scores"][1][0] = .899
    assert not study.accept(other, "weak")


def test_stale_and_non_finite_records_are_rejected():
    for scores in ([[1., .9]], [[np.nan, 0.]]*4, [[1.1, .9]]*4, [[-.1, .2]]*4):
        with pytest.raises(ValueError):
            study.accept(dict(scores=scores))
    for notes in ([], [dict(index=1, old="a", new="c")]*2, [dict(index=0, old="a", new="c")]):
        with pytest.raises(ValueError):
            study.select("baa", "bca", notes)
    with pytest.raises(ValueError):
        study.select("", "", [], "typo")
    assert study.select("baa", "bca", [dict(index=1, old="a", new="c")])


def test_shared_geometry_recovers_a_matching_image():
    ink = np.zeros((13, 27), np.float32)
    ink[1:-1, 3:6] = 1.
    ink[4:9, 4:22] = .8
    bounds = [study.extent(ink, axis) for axis in range(2)]
    best, centered = study.score(ink, ink, bounds)
    assert np.allclose((best, centered), (1., 1.))
    alt, direct = study.score(ink[:, ::-1], ink, bounds)
    assert direct <= alt < .90
    assert np.allclose(study.score(np.pad(ink, ((4, 6), (3, 6))), ink, bounds), (1., 1.))


def test_blanks_and_crop_limits_are_checked_without_using_a_local_font():
    fake = object.__new__(study.Library)
    pic = Image.new("RGB", (30, 12), "white")
    first = dict(index=0, old="b", new="g")
    assert fake.measure(pic, "bag", "gag", [first]) == [first]
    assert fake.measure(pic, "bag", "gag", [dict(first, box=[0, 0, 30, 12])]) == [first]
    for items in ([], [first, first], [dict(first, new="c")], [dict(first, box=[-1, 0, 30, 12])]):
        with pytest.raises(ValueError):
            fake.measure(pic, "bag", "gag", items)
    with pytest.raises(ValueError):
        study.Library(["unused"]*4)


def test_full_word_holds_other_proposals_constant():
    fake = object.__new__(study.Library)
    fake.fonts = [None]*4
    rendered = []
    ink = np.zeros((8, 24), np.float32)
    ink[2:6, 6:18] = 1.

    def render(_, word):
        rendered.append(word)
        return (ink,)

    fake.render = render
    pic = Image.fromarray(((1-ink)*255).astype(np.uint8).reshape(8, 8, 3))
    items = [dict(v, box=[0, 0, 8, 8], face=1) for v in study.print_support.edits("a bat.", "a car.")]
    assert len(fake.measure(pic, "a bat.", "a car.", items)) == 2
    assert rendered == ["bar.", "car."]*4+["cat.", "car."]*4

def test_different_font_and_margin_are_both_required():
    old = dict(face=0, scores=[[.97, .93], [.88, .92], [.90, .88], [.94, .91]])
    assert study.accept(old)
    assert not study.accept(old, "margin_only")
    assert not study.accept(old, "free_face")
    assert not study.accept(dict(old, face=1))
    weak = dict(face=0, scores=[[.94, .95], [.956, .93], [.923, .91], [.86, .90]])
    assert study.accept(weak)
    assert not study.accept(weak, "different")
    assert not study.accept(weak, "sensitive")
    assert study.accept(weak, "tolerant")
    with pytest.raises(ValueError):
        study.accept(dict(weak, face=3))

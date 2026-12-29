import math

import numpy as np
from PIL import Image
import pytest

from ocr_mech.interventions import nearby_ink as ink


def test_matched_windows_include_blank_and_two_renderings(monkeypatch):
    data = np.repeat(np.arange(200, dtype=np.uint8)[None, :], 40, axis=0)
    image = Image.fromarray(data).convert("RGB")
    paper = (249, 249, 249)
    monkeypatch.setattr(ink, "printed", lambda t, size, *_: Image.new("RGB", size, (ord(t), 0, 0)))
    views = ink.panels(image, (20, 60, 40), 0.2, ("a", "b"), paper, None)
    assert len(views) == 7 and {im.size for im in views} == {(40, 40)}
    sample = [im.getpixel((0, 0))[0] for im in views]
    assert sample == [20, 144, 0, 50, 249, 97, 98]


def test_empty_side_of_an_indel_borrows_context():
    assert ink.fragments("昨日", dict(pred="昨今日本", span=[1, 1, 1, 2])) == ("昨日", "昨今日")
    assert ink.fragments("车站", dict(pred="站", span=[0, 1, 0, 0])) == ("车站", "站")
    assert ink.fragments("同志", dict(pred="同事", span=[1, 2, 1, 2])) == ("志", "事")


def test_left_and_right_neighbors_keep_a_different_half():
    im = Image.new("RGB", (120, 40), "black")
    sides = ink.neighbors(im, np.zeros((40, 120)), (255, 255, 255), 0.5, 40, "他来过", "他去过")
    assert set(sides) == {"left", "right"}
    for name, ((view, erased), text) in sides.items():
        assert view.size == erased.size == (80, 40)
        assert not np.asarray(view).any()
        left, right = np.asarray(erased)[:, 0:40], np.asarray(erased)[:, 40:]
        if name == "left":
            assert text == ("他来", "他去") and not left.any() and right.all()
        else:
            assert text == ("来过", "去过") and left.all() and not right.any()


def test_no_artificial_neighbor_for_single_character_or_word():
    im = Image.new("RGB", (80, 40))
    args = im, np.zeros((40, 80)), (255, 255, 255), 0.25, 40
    assert set(ink.neighbors(*args, "他来", "我来")) == {"right"}
    for a, b in (("字", "学"), ("他来", "他"), ("abc", "abd")):
        assert not ink.neighbors(*args, a, b)


def test_requires_support_and_removal_on_the_same_side():
    p = dict(required=2, adjacent=dict(left=[-1, -6], right=[3, 3]),
             local=dict(cursor=dict(after=math.log(0.5), gaps=[2])))
    flags = ink.validate(p)
    assert flags["side_erased"] and flags["side_direction"] and flags["absolute"]
    assert not flags["one_side"] and not flags["both_sides"]
    p["adjacent"].update(left=[1, -2])
    assert ink.validate(p)["one_side"] and not ink.validate(p)["both_sides"]
    p["adjacent"].pop("right")
    assert not ink.validate(p)["both_sides"]
    p["adjacent"]["left"][0] = float("nan")
    with pytest.raises(ValueError):
        ink.validate(p)


def test_first_choice_cannot_be_replaced_by_lower_scoring_winner_after_veto():
    def item(text, near, sides):
        v = dict(gaps=[near, 0, 0, 0, 0, -5, 5], after=-0.1)
        return dict(pred=text, margin=-0.2, full=0, cover=0, local=dict(cursor=v, uniform=v),
                    adjacent=sides, required=1)

    data = dict(proposals=[item("可以", 7, {"left": [-2, -2]}), item("以己", 5, {"left": [2, -4]})])
    result = ink.select("可己", data, legacy=False)
    assert result["strict"] == "可以" and result["one_side"] == "可己"
    assert "fixed_strict" not in result

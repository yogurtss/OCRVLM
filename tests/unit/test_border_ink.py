from dataclasses import asdict

import numpy as np
from PIL import Image, ImageOps
import pytest

from ocr_mech.data.double_rows import choose_links, merge_rows, synthetic_pair
from ocr_mech.interventions.border_ink import verify, border_ratio
from ocr_mech.interventions.line_scope import Band
from ocr_mech.metrics.border_ink import compare_lines


def make_image(end=100):
    x = np.full((100, 600), 255, dtype=np.uint8)
    x[12:53, 40:580:2] = 0
    x[70:end, 55:505:3] = 0
    return Image.fromarray(x)


@pytest.mark.parametrize("flipped", [False, True])
def test_border_polarity_and_padding(flipped):
    image = make_image()
    band = Band(0, -1, 0.6, 0, 0.75)
    if flipped:
        image = ImageOps.flip(image)
        band = Band(0, 0.4, 2, 0, 0.75)
    side = "above" if flipped else "below"
    assert border_ratio(image, band) == (1, side)
    assert border_ratio(ImageOps.invert(image), band) == (1, side)
    assert border_ratio(ImageOps.expand(image, (0, 4), fill=255), band) == (0, side)


@pytest.mark.parametrize("route", ["center", "shorter"])
def test_border_policy_preserves_original_on_veto(route):
    base = dict(pred="give me two lines", n_tokens=5, at_limit=False)
    band = asdict(Band(0, -1, 0.6, 0, 0.75))
    stats = dict(route=route, band=band, isolation=dict(band=band))
    new = ("give me", 2, stats)
    assert verify(make_image(), base, new, min_ratio=0.25)[:2] == new[:2]
    assert verify(make_image(96), base, new, min_ratio=0.25)[:2] == (base["pred"], 5)
    assert verify(make_image(), base, ("gi...es", 3, stats), min_ratio=0.25)[:2] == (
        base["pred"],
        5,
    )
    assert (
        verify(make_image(), dict(base, at_limit=True), ("gi...es", 3, stats), min_ratio=0.25)[0]
        == "gi...es"
    )
    other = ("go", 1, dict(route="fields"))
    assert verify(make_image(), base, other, min_ratio=0.25) == other
    with pytest.raises(ValueError):
        verify(make_image(), base, new, min_ratio=-1)


def test_assembly_keeps_overlap_and_excludes_bad_registrations():
    pytest.importorskip("cv2")
    source = Image.new("RGB", (32, 12), "red")
    second = Image.new("RGB", (30, 14), "blue")
    out, offset = merge_rows(source, second, [[1, 0, -4], [0, 1, -9]])
    assert offset == (4, 9) and out.size == (36, 21)
    assert out.crop((4, 9, 36, 21)).tobytes() == source.tobytes()
    assert out.getpixel((0, 0)) == (0, 0, 255)
    good = dict(donor=77, dy=0.5, cosine=0.99, span=0.8)
    links = {
        75: {"below": good, "above": dict(good, donor=81)},
        85: {"below": dict(good, donor=88, span=0.1)},
    }
    assert choose_links(links, {i: "测试排版行框对齐字数要求" for i in (75, 77, 85, 88)}) == [
        (75, "below")
    ]


def test_complete_and_partial_without_confusing_target():
    levels = synthetic_pair(make_image(), make_image(90))
    assert levels["full_pad"].height == levels["full"].height + 16
    target, other = "今天天气真好", "明天准备上课"
    rows = [
        dict(
            sample_id="s",
            group_id="g",
            gt=target + "\n" + other,
            meta=dict(first=target, second=other),
        )
    ]
    base = dict(s=dict(pred=target + "\n" + other))
    methods = {"baseline": base, "test": dict(s=dict(pred=target))}
    full, lost = list(compare_lines(rows, methods))
    assert full["both"] == 1 and lost["lost_one"] == lost["lost_both"] == 1
    assert lost["net_edits_saved"] == -len(other)

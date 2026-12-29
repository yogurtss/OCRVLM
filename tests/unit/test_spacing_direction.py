from copy import deepcopy

import numpy as np
from PIL import ImageFont
import pytest

from ocr_mech.metrics import spacing_direction as sd


ROW = dict(normal="climate", altered="clinate",
           lines=["Here is the note.", "A warm {} helps the plants.", "It was copied by hand."])


def test_orientation_does_not_assume_the_rare_letter_is_wide():
    assert sd.direction(ROW) == -1
    assert sd.direction(dict(ROW, normal="clinate", altered="climate")) == 1
    with pytest.raises(ValueError):
        sd.direction(dict(ROW, normal="amine", altered="anine"))


def test_further_spacing_keeps_the_central_three_glyphs():
    assert sd.shifts(6, 2, "local") == [-1, -1, 0, 1, 1, 1]
    assert sd.shifts(6, 2, "remote") == [-1, 0, 0, 0, 1, 1]
    assert sd.shifts(6, 2, "tight") == [0]*6
    with pytest.raises(ValueError):
        sd.shifts(5, 1, "remote")


def test_tile_bytes_and_shift_failures():
    images, spec = sd.tile_views(ROW, ImageFont.load_default(size=84))
    for g in ("X", "O"):
        assert len({int(np.asarray(images[k+"_"+g]).sum()) for k in sd.TILES}) == 1
    tiles = deepcopy(spec["tiles"])
    tiles["local_X"][0][0] += 1
    with pytest.raises(ValueError):
        sd.verify(images, spec["box"], tiles, spec["position"])
    images["remote_O"].putpixel((0, 0), (0, 0, 0))
    with pytest.raises(ValueError):
        sd.verify(images, **spec)


def test_distinguish_wider_from_altered_and_location_from_extent():
    values = {g+k+p: dict.fromkeys(sd.FIELDS, float(g == "X")+3*(k == "O")+int(p))
              for g in "OX" for k in "OX" for p in "01"}
    for g in "OX":
        for k, loc in zip(sd.TILES, (0, 2, 1), strict=True):
            values[k+"_"+g] = dict.fromkeys(sd.FIELDS, 5*(g == "X")+loc)
    a = sd.contrast(values, -1)
    assert a["compressed_first"] == 3 and a["compressed_width"] == -3
    assert a["local_word"] == 2 and a["local_word_width"] == -2
    assert a["specific_first"] == a["specific_word"] == 1
    assert a["local_first_O"] == a["local_first_X"]


def test_unit_is_word_even_when_fonts_agree():
    trials = [dict(page=i, face=f, direction=1 if i % 2 else -1, effects=dict.fromkeys(sd.PRIMARY, 2.0))
              for i in range(32) for f in ("a", "b")]
    rows = [dict(model="toy", **r) for r in sd.aggregate(trials, ("a", "b"), 17)]
    table = sd.adjusted(rows, ["toy"])
    for r in table:
        if r["primary"]:
            assert r["positive"] == r["n"] == 32 and r["p_holm"] == 8/2**31
        else:
            assert "p_holm" not in r
    with pytest.raises(ValueError):
        list(sd.aggregate(trials[:-1], ("a", "b"), 17))
    with pytest.raises(ValueError):
        sd.adjusted(rows, ["toy", "missing"])

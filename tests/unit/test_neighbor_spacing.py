from pathlib import Path
import sys

import numpy as np
from PIL import ImageFont
import pytest

from ocr_mech.metrics import neighbor_spacing as q

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import probe_neighbor_spacing as probe


ROW = dict(normal="family", altered="fanily",
           lines=["The {} has two daughters.", "One likes red.", "One likes blue."])


def test_factorial_contrast_and_average_phase():
    scores = {"O": -4, "X": 2}
    for g, ink in zip("OX_", [0, 3, -1], strict=True):
        for s, position in zip("OX", [0, 2], strict=True):
            for p in "01":
                scores[g+s+p] = ink + position + 4*(g+s == "XX") + 3*int(p)
    effects = q.effects(scores, dict(X=6, O=10))
    assert effects == dict(natural=6, glyph=5, spacing=4, empty=2, joint=9, interaction=4, center=5,
                           gap_scale=4)


def test_require_interior_change():
    assert q.large(ROW)
    assert q.changed(ROW) == ("fa", dict(O="m", X="n"), "ily")
    assert not q.large(dict(ROW, normal="pieces", altered="picces"))
    with pytest.raises(ValueError):
        q.large(dict(ROW, altered="tamily"))


@pytest.mark.parametrize("condition", list(q.printout.RENDER))
def test_strip_is_fixed_under_spacing(condition):
    font = ImageFont.load_default(size=q.printout.RENDER[condition][0]*q.printout.SCALE)
    views, info = q.layout(ROW, font, condition)
    a, b, c, d = info["strip"]
    assert len(views) == 14 and info["widths"]["O"] > info["widths"]["X"]
    pixels = {k: np.asarray(v) for k, v in views.items()}
    assert np.all(pixels["_O0"][b:d, a:c] == 255)
    assert np.array_equal(pixels["OO0"][b:d, a:c], pixels["OX1"][b:d, a:c])
    assert not np.array_equal(pixels["OO0"], pixels["OX1"])
    views["OO1"].putpixel((0, 0), (0, 0, 0))
    with pytest.raises(ValueError, match="unrelated"):
        q.validate(views, info["strip"], info["box"], info["widths"])


def test_equal_width_and_mismatched_grids():
    hashes = {g+s+p: g for g in "OX_" for s in "OX" for p in "01"}
    identity = dict(pixels=dict(hashes, O="A", X="B"), widths=dict(O=5, X=5))
    results = {h: dict(grid=[1, 2, 6], x=x, o=1) for x, h in enumerate("OX_AB")}
    effects = probe.verify(results, identity)
    assert effects["glyph"] == effects["natural"] == 1
    assert effects["spacing"] == effects["empty"] == effects["interaction"] == 0
    results["O"]["grid"] = [1, 2, 8]
    with pytest.raises(ValueError, match="grid"):
        probe.verify(results, identity)


def test_each_passage_is_one_observation():
    trials = [dict(id=f"{i}-{f}-{r}", page=i, wide=i < 8, face=f, render=r,
                   **dict.fromkeys(q.TERMS, 1))
              for i in range(20) for f in [q.MONO, "a", "b", "c"] for r in q.printout.RENDER]
    rows = list(q.summarize("toy", trials, 17))
    primary = [r for r in q.adjust(rows, ["toy"]) if r["primary"]]
    assert len(primary) == 2
    assert all(row["n"] == 8 and row["count"] == 72 and row["p_holm"] == 4/256 for row in primary)
    with pytest.raises(ValueError):
        q.adjust(rows, ["toy", "other"])
    with pytest.raises(ValueError):
        list(q.summarize("toy", trials[:-1], 17))

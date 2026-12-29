from pathlib import Path

from PIL import Image
import pytest

from ocr_mech.interventions.marked_boundaries import controls, extract, geometry, render
from ocr_mech.interventions.tagged_lines import tags


def test_rendering_only_changes_the_margins():
    font = Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf")
    if not font.exists():
        pytest.skip("DejaVu Sans Mono unavailable")
    im = Image.new("RGB", (400, 68), "teal")
    assert geometry(im) is None
    pad = 70
    blank, left, right, both = render(
        im, tags("47"), font, dict(width=pad, size=28, left=18, right=50)
    )
    for view in (blank, left, right, both):
        assert view.crop((pad, 0, pad + 400, 68)).tobytes() == im.tobytes()
    assert blank.tobytes() != left.tobytes() and right.tobytes() != both.tobytes()
    assert both.crop((0, 0, 70, 68)).tobytes() == left.crop((0, 0, 70, 68)).tobytes()
    assert both.crop((470, 0, 540, 68)).tobytes() == right.crop((470, 0, 540, 68)).tobytes()


def test_closed_interval_and_abstention():
    marks = tags("47")
    assert extract("x [4] test [7] y", marks, forced=False) == "test"
    assert extract("test [7] y", marks) == "test"
    for bad in ["test", "abc [7]", "te\nst [7]", "test [4] [7]", "abc�z [7]"]:
        assert extract(bad, marks) is None
    base = dict(pred="wrong prefix plus test", at_limit=False)
    assert set(controls(base, {}, marks).values()) == {base["pred"]}
    # The closing tag was already observed before the free continuation hit the limit.
    obs = dict(forced={"both": dict(pred=" test [7] more", truncated=True)})
    parts = controls(base, obs, marks)
    assert parts["forced_both"] == parts["forced_checked"] == "test"
    assert parts["forced_both_loose"] == parts["native_both"] == base["pred"]

from pathlib import Path
import sys

from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import probe_white_padding as white


def sample():
    image = Image.new("RGB", (17, 19), "white")
    image.putpixel((2, 0), (255, 255, 254))
    image.putpixel((9, 15), (20, 0, 50))
    return image


@pytest.mark.parametrize("pad", [0, 1, 8, 21])
def test_symmetric_pad_is_reversible_and_idempotent(pad):
    original = sample()
    result, n = white.trim(white.expand(original, pad))
    assert n == pad and result == original
    assert white.trim(result) == (result, 0)


def test_all_white_and_one_sided_margins_are_preserved():
    blank = Image.new("RGB", (14, 10), "white")
    assert white.trim(blank) == (blank, 0)
    im = sample()
    assert white.trim(im) == (im, 0)
    with pytest.raises(ValueError, match="RGB"):
        white.trim(im.convert("L"))


def test_same_canvas_moves_no_ink_after_choosing_a_mask(monkeypatch):
    core = sample()
    source = white.expand(core, 8)
    masked = core.copy()
    masked.putpixel((2, 0), (255, 255, 255))

    def fake(image):
        trigger = image == core
        return (masked if trigger else image), dict(masked_input=trigger)

    monkeypatch.setattr(white, "views", fake)
    images, decision = white.arms(source)
    assert decision["mask"] and not decision["padded_mask"]
    assert images["trimmed_raw"] == core and images["trimmed_grid"] == masked
    assert images["padded_raw"] == source and images["padded_grid"] == source
    assert images["same_canvas"] == white.expand(masked, 8)
    assert white.selected(source) == (masked, 8, True)
    assert white.selected(source, keep_canvas=True) == (images["same_canvas"], 8, True)


def test_reuse_generation_only_for_identical_pixels(monkeypatch):
    im = sample()
    alt = im.copy()
    alt.putpixel((1, 0), (0, 0, 0))
    calls = []

    def mock(reader, path, pixels, info, mask, joint):
        calls.append(pixels)
        return {"pred": str(len(calls))}

    monkeypatch.setattr(white.cross, "single", mock)
    data = white.generate(None, dict(padded_grid=im, padded_raw=im.copy(), same_canvas=alt))
    assert calls == [im, alt]
    assert data["padded_grid"] == data["padded_raw"] != data["same_canvas"]


def test_aggregate_retains_all_unmasked_rows_and_positive_saved_edits(monkeypatch):
    monkeypatch.setitem(white.GROUPS, "hwdb_cells", 2)
    cases = {k: dict(mask=k == "a", padded_mask=False) for k in "ab"}
    items = {
        k: {n: dict(pred="错" if k == "a" and n.startswith("padded") else "对", at_limit=False)
            for n in (*white.FRESH, "trimmed_raw", "trimmed_grid")}
        for k in cases
    }
    rows = [dict(sample_id=k, gt="对", group_id=k, source="casia_hwdb2") for k in cases]
    scores = list(white.assess("hwdb_cells", "ovis", rows, items, cases))
    assert scores[0]["score"] == 0.5 and scores[-1]["score"] == 1
    assert scores[-1]["delta"] == -0.5 and scores[-1]["net_edits_saved"] == 1
    assert all(r["masks"] == 1 and r["n"] == 2 for r in scores)
    with pytest.raises(ValueError, match="Missing"):
        list(white.assess("hwdb_cells", "ovis", rows[1:], items, cases))

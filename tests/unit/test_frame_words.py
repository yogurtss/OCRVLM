from pathlib import Path
import sys
from types import SimpleNamespace

from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import probe_frame_words as probe
import read_frame_words as frame


def box(x=1, y=2, r=8, b=9):
    return [x, y, r, b]


@pytest.mark.parametrize("bounds", [box(0), box(y=0), box(r=10), box(b=10)])
def test_frame_checks_all_four_pixel_boundaries(bounds):
    assert frame.at_frame((10, 10), bounds)
    assert not frame.at_frame((10, 10), box())


@pytest.mark.parametrize("bounds", [box(-1), box(y=10), box(r=11), box(b=2)])
def test_frame_rejects_wrong_coordinates(bounds):
    with pytest.raises(ValueError):
        frame.at_frame((10, 10), bounds)


A = dict(start=0, end=4, old="able", new="eble", box=box())
B = dict(start=5, end=9, old="plan", new="plon", box=box(b=10))
C = dict(start=10, end=14, old="only", new="onlv", box=box(x=0))


def test_filter_keeps_other_letters_and_rejects_nonlocal_and_out_of_budget():
    ctx = SimpleNamespace(encode=lambda x: [1, 2], tok=SimpleNamespace(decode=lambda ids, **kw: "eble plan only"))
    data = ((10, 10), "able plan only", "eble plon only", "eble plon onlv", [A, B], [C])
    ok = frame.protect(ctx, *data, 3)
    assert ok["removed"] == [B, C] and ok["pred"] == "eble plan only"
    denied = frame.protect(ctx, *data, 2)
    assert denied["pred"] == "eble plon onlv" and denied["refused"]
    assert frame.protect(ctx, *data[:3], "other", [A, B], [], 3)["route"] == "nonlocal"
    assert frame.protect(ctx, data[0], data[1], "eble plon only", "eble plon only",
                         [B], [], 3)["route"] == "nonlocal"
    assert frame.protect(None, data[0], data[1], "able plon only", "able plon only",
                         [B], [], 3)["pred"] == data[1]
    assert frame.protect(None, data[0], data[1], "eble plan only", "eble plan only",
                         [A], [], 3)["route"] == "inside"


def test_image_reader_restores_its_decoder_if_the_saved_model_fails(monkeypatch):
    reader = frame.FrameReader.__new__(frame.FrameReader)
    original = object()
    reader.decoder = original
    reader.scope = "paragraph"

    def fail(self, path):
        assert isinstance(self.decoder, frame.RecordWords)
        raise RuntimeError("stopped")

    monkeypatch.setattr(frame.CheckedReader, "read", fail)
    with pytest.raises(RuntimeError, match="stopped"):
        reader.read("unused")
    assert reader.decoder is original


def test_restore_only_missing_rows_without_changing_the_word_view():
    full = Image.new("RGB", (30, 12), "white")
    full.paste("black", (4, 6, 6, 11))
    full.paste("red", (16, 5, 19, 10))
    crop = full.crop((0, 0, 30, 8))
    views = {(v, n): im for v, n, im in probe.variants(crop, full, (2, 0, 24, 8))}
    assert len(views) == 15
    assert views["raw", "real"].tobytes() == full.crop((2, 0, 24, 12)).tobytes()
    for name in ("raw", "gap", "spaced"):
        controls = [views[name, k] for k in ("real", "mirror", "flip", "blank")]
        assert len({v.tobytes() for v in controls}) == 4
        assert len({v.size for v in controls}) == 1
        for img in controls:
            assert img.crop((0, 0, img.width, 8)).tobytes() == views[name, "crop"].tobytes()
    crop.putpixel((29, 7), (0, 255, 0))
    with pytest.raises(ValueError, match="Mismatched"):
        list(probe.variants(crop, full, (2, 0, 24, 8)))

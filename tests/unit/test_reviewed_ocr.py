from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import read_reviewed_ocr as reader


def test_output_conventions_share_the_same_native_input():
    raw = r"\hat{\bf p}"
    checked = r"\hat{\bf q}"
    v = reader.present("formula", raw, checked)
    assert set(v) == set(reader.VARIANTS)
    assert v["native"] == raw and v["review"] == checked
    assert v["native_format"] == r"\hat{\mathbf{p}}"
    assert v["review_format"] == v["retain"] == r"\hat{\mathbf{q}}"
    w = reader.present("paragraph", "P_{x}", "Px")
    assert w["retain"] == w["native"]
    assert w["review"] == w["review_format"] == "Px"
    with pytest.raises(ValueError):
        reader.present("unknown", "x", "x")


@pytest.mark.parametrize("kind", reader.KINDS)
def test_routing_keeps_counts_and_only_relabels_explicit_scripts(monkeypatch, kind):
    calls = []

    def fake(*args):
        calls.append(args)
        return SimpleNamespace(read=lambda p: dict(original="O₁", pred="X₁", method="stub", pp6_forwards=3))

    key = dict(table="MarkerReader", paragraph="RetainedReader").get(kind, "CheckedReader")
    monkeypatch.setattr(reader, key, fake)
    if kind == "paragraph":
        with pytest.raises(ValueError, match="font"):
            reader.Review({}, "stub", kind, "cpu")
    item = reader.Review({}, "stub", kind, "cpu", "one", "two").read("test")
    assert len(calls) == 1
    assert item["pred"] == item["variants"]["review"] == "X₁"
    assert item["variants"]["review_format"] == ("X_{1}" if kind == "paragraph" else "X₁")
    assert item["pp6_forwards"] == 3

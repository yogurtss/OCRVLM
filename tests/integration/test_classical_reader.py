from types import SimpleNamespace

import pytest
from PIL import Image

from ocr_mech.experiments import classical, classical_reader


def make_reader(monkeypatch, draft):
    tok = SimpleNamespace(decode=lambda ids, **_: "".join(ids))
    monkeypatch.setattr(classical, "reader", lambda *_: SimpleNamespace(encode=list, tok=tok))
    monkeypatch.setattr(classical, "observe", lambda *_: draft)
    cfg = {"runtime": {"max_new_tokens": {"text": 64}}}
    return classical_reader.ClassicalReader(cfg, "unused", "cpu", [])


def test_standalone_rejects_cutoff_before_opening_fonts_or_auxiliary_model(monkeypatch):
    reader = make_reader(monkeypatch, {"pred": "unfinished", "truncated": True})
    image = Image.new("L", (30, 20), 255)
    for method in classical_reader.METHODS:
        result = reader.read(image, method)
        assert result["pred"] == "unfinished" and result["refused"]
    assert not {"pp6", "engine", "hanzi"}.intersection(vars(reader))
    with pytest.raises(ValueError):
        reader.read(image, "unknown")


def test_standalone_chinese_vote_returns_edit_locations(monkeypatch):
    reader = make_reader(monkeypatch, {"pred": "这篇文章讨论的问题", "truncated": False})
    reader.hanzi = SimpleNamespace(read=lambda _: {"pred": "这篇文章讨仑的间题"})
    reader.pp6 = SimpleNamespace(read=lambda _: ("这篇文章讨论的间题", []))
    out = reader.read(Image.new("L", (300, 32), 255), "hanzi_vote")
    assert out["pred"] == "这篇文章讨论的间题"
    assert out["edits"] == [{"start": 7, "old": "问", "new": "间"}]


def test_standalone_no_candidates_needs_no_second_reader(monkeypatch):
    reader = make_reader(monkeypatch, {"pred": "A small boat.", "truncated": False})
    reader.engine = SimpleNamespace(inspect=lambda *_: {"words": []})
    out = reader.read(Image.new("L", (100, 32), 255))
    assert out["pred"] == out["original"]
    assert out["scores"] == out["edits"] == []
    assert "pp6" not in vars(reader)


def test_standalone_reports_chosen_template_without_local_directory(monkeypatch):
    reader = make_reader(monkeypatch, {"pred": "A small boat.", "truncated": False})
    reader.fonts = ["base.ttf"] * 4 + ["fonts/extra.ttf"]
    reader.engine = SimpleNamespace(inspect=lambda *_: {"words": [], "layout": {"face": 4}})
    out = reader.read(Image.new("L", (100, 32), 255))
    assert out["template_font"] == "extra.ttf"
    assert out["pred"] == out["original"]


def test_strict_second_pass_keeps_only_supported_doubles(monkeypatch):
    reader = make_reader(monkeypatch, {"pred": "red boat", "truncated": False})
    reader.engine = SimpleNamespace(inspect=lambda *_: {"words": []}, words=object())
    edits = [
        {"start": 0, "old": "red", "new": "redd", "ink": 0.95, "robust": False},
        {"start": 4, "old": "boat", "new": "boatt", "ink": 0.93, "robust": True},
    ]
    monkeypatch.setattr(classical_reader.glyph_doubles, "additions", lambda *a: edits)
    out = reader.read(Image.new("L", (100, 32), 255), "double_strict")
    assert out["pred"] == "red boatt" and out["doubles"] == edits[1:]

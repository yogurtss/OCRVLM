from types import SimpleNamespace

import pytest
from PIL import Image

from ocr_mech.interventions import grid_retry


def native(text="开头多余正文准确结尾", **meta):
    return dict(pred=text, at_limit=False, masked_input=False) | meta


def test_require_positive_evidence_and_no_veto(monkeypatch):
    image = Image.new("RGB", (120, 15))
    marker = object()
    gate = {"band": marker, "ratio": 0.25, "support": (0.6, 0.4), "cells": False}
    monkeypatch.setattr(grid_retry.edge_replay, "request", lambda i, t: (gate["band"], ""))
    monkeypatch.setattr(grid_retry.border_ink, "border_ratio", lambda i, b: (gate["ratio"], "up"))
    monkeypatch.setattr(grid_retry.ruled_paper, "rule_support", lambda i: gate["support"])
    monkeypatch.setattr(grid_retry.cell_grid, "detect", lambda i: gate["cells"])
    assert grid_retry.candidate(image, native()) is marker
    for flag in ("at_limit", "masked_input"):
        assert grid_retry.candidate(image, native(**{flag: True})) is None
    for key, value in [("band", None), ("ratio", 0.249), ("support", (0.6, 0.6)), ("cells", True)]:
        saved = gate[key]
        gate[key] = value
        assert grid_retry.candidate(image, native()) is None
        gate[key] = saved


@pytest.mark.parametrize(
    "text,limit",
    [
        ("正文准确", True),
        ("正文�确", False),
        ("正文\n准确", False),
        ("正文", False),
        ("开头结尾", False),
        ("开头正文准确结尾", False),
        ("", False),
    ],
)
def test_shortening_alone_is_insufficient(text, limit):
    raw, fields = native(), {"pred": "同图复核"}
    choice = grid_retry.choose(raw, fields, dict(pred=text, truncated=limit))
    for prefix in ("grid", "retry", "newline"):
        assert choice[prefix + "_line"] == raw["pred"]
        assert choice[prefix + "_fields"] == fields["pred"]


@pytest.mark.parametrize("nl", [True, False])
def test_dense_single_line_and_newline_control(nl):
    raw = native(("开头多余\n" if nl else "开头多余") + "正文准确结尾")
    fields = {"pred": "独立复核"}
    shorter = dict(pred="正文准确结尾", truncated=False)
    choice = grid_retry.choose(raw, fields, shorter)
    assert choice["retry_line"] == choice["retry_fields"] == shorter["pred"]
    assert choice["newline_line"] == (shorter["pred"] if nl else raw["pred"])
    assert choice["newline_fields"] == (shorter["pred"] if nl else fields["pred"])
    for flag in ("at_limit", "masked_input"):
        refused = grid_retry.choose(raw | {flag: True}, fields, shorter)
        assert refused["retry_fields"] == fields["pred"]


@pytest.mark.parametrize("method", ["grid_line", "grid_fields"])
@pytest.mark.parametrize("trigger,truncated", [(True, True), (True, False), (False, False)])
def test_native_reader_only_uses_fields_after_refusal(tmp_path, monkeypatch, method, trigger, truncated):
    original = native()
    calls = []
    path = tmp_path / "opaque.png"
    Image.new("L", (140, 16), 255).save(path)
    meta = dict(task="text", sample_id="crop", source="unknown", quadrant="unknown")

    def predict(item, data, branch, cache):
        assert item == path and data == meta
        calls.append(branch)
        if branch == "grid_line":
            assert cache == {}
            return original
        assert branch == "grid_fields" and cache["grid_line"] is original
        return {"pred": "复核内容"}

    def decode(inputs, task, limit, name):
        assert task == "text" and limit == 5 and name == "baseline"
        assert inputs[1] == meta and inputs[0].mode == "RGB"
        assert inputs[0].getpixel((0, 0)) == (0, 0, 0)
        calls.append("extra")
        return "正文准确结尾", limit if truncated else limit - 1, {}

    band = SimpleNamespace(isolate=lambda image: Image.new("RGB", image.size))
    monkeypatch.setattr(grid_retry, "candidate", lambda i, f: band if trigger else None)
    decoder = SimpleNamespace(
        predict=predict, decode=decode, adapter=SimpleNamespace(prepare=lambda i, m: (i, m)),
        cfg={"runtime": {"max_new_tokens": {"text": 5}}},
    )
    reader = SimpleNamespace(decoder=decoder, scope="line", method=method)
    result = grid_retry.transcribe(reader, path)
    use = trigger and not truncated
    check = method == "grid_fields" and not use
    final = "正文准确结尾" if use else "复核内容" if check else original["pred"]
    assert result == dict(pred=final, initial=original["pred"], retried=trigger, accepted=use)
    assert calls == ["grid_line"] + ["extra"] * trigger + ["grid_fields"] * check
    reader.scope = "block"
    with pytest.raises(ValueError, match="grid line"):
        grid_retry.transcribe(reader, path)

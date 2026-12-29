from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from PIL import Image

from ocr_mech.experiments import frozen_inference
from ocr_mech.interventions import word_literal as literal


UNDERLINED = r"\(\underline{\text{Word}}\)"


@pytest.mark.parametrize("value", [
    r"\(\underline{\text{123}}\)", r"\(\underline{\text{筆跡}}\)", r"\(\underline{Word}\)",
    UNDERLINED + ".", "The" + UNDERLINED, r"\(\frac{W}{x}\)", "Word", "", r"\(\text{Test}\)",
])
def test_no_general_latex_rewrite(value):
    assert literal.literal(value) == value
    assert literal.literal(UNDERLINED) == "Word"


def test_disagreement_is_a_reason_to_check_not_to_change():
    raw = dict(pred="cat", truncated=False)
    gap = dict(pred="cu t", truncated=False)
    assert literal.decide(raw, "cut", gap) == "cut"
    assert literal.decide(raw, "cot", gap) == "cat"
    assert literal.decide(raw, "cut", dict(gap, truncated=True)) == "cat"
    assert literal.decide(raw, "cut", dict(gap, pred="")) == "cat"
    assert literal.decide(raw, "cut", None) == "cat"
    assert literal.decide(dict(raw, truncated=True), "cut", gap) == "cat"
    assert literal.decide(raw, "cuts", dict(gap, pred="cuts")) == "cat"


@pytest.mark.parametrize("method,raw,other,pred,views,extra", [
    ("literal", UNDERLINED, "Word", "Word", 0, 0),
    ("gap_once", UNDERLINED, "Word", UNDERLINED, 0, 1),
    ("literal_gap", UNDERLINED, "Word", "Word", 0, 1),
    ("literal_gap", "Word", "Word", "Word", 0, 1),
    ("gap_once", "cat", "cut", "cut", 1, 1),
    ("gap_once", "cat", "cot", "cat", 1, 1),
    ("literal_gap", "ct", "cut", "cut", 1, 1),
])
def test_at_most_one_extra_word_inference(tmp_path, monkeypatch, method, raw, other, pred, views, extra):
    cfg = yaml.safe_load((Path(__file__).parents[2] / "configs/server.yaml").read_text())
    cfg["models"]["paddle18"]["path"] = str(tmp_path)
    path = tmp_path / "crop.png"
    Image.new("RGB", (60, 20), "white").save(path)
    ctx = SimpleNamespace(model=torch.nn.Identity().eval())
    ctc = SimpleNamespace(model=torch.nn.Identity().eval())
    calls = []

    def prepare(images, task):
        assert len(images) == 1 and task == "text"
        calls.append(images[0].size)
        return images[0]

    def greedy(image, limit):
        assert not torch.is_grad_enabled() and limit == 48
        yield dict(pred=raw if image.width == 60 else "cu t", truncated=False)

    def read(image):
        assert image.size == (60, 20)
        ctc.model(torch.zeros(1))
        return (other,)

    ctx.prepare, ctx.greedy, ctc.read = prepare, greedy, read
    monkeypatch.setattr(frozen_inference, "line_context", lambda *a: ctx)
    monkeypatch.setattr(frozen_inference, "LineCTC", lambda *a: ctc)
    result = frozen_inference.FrozenReader(cfg, "paddle18", "word", method, "cpu").read(path)
    assert result["original"] == raw and result["pred"] == pred
    assert result["transformed_views"] == views and result["pp6_forwards"] == extra
    assert calls == [(60, 20)] + [(76, 20)] * views
    assert result["format_removed"] == (raw == UNDERLINED and pred == "Word")
    assert not ctc.model._forward_hooks

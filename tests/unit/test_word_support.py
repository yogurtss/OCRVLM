from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from PIL import Image

from ocr_mech.experiments import frozen_inference
from ocr_mech.interventions import word_support as support


def reads(**overrides):
    words = dict(raw="cat", gap="c ut", reverse="ut c", left="c", right="ut", spaced="c u t")
    return {k: dict(pred=v, truncated=False) for k, v in (words | overrides).items()}


@pytest.mark.parametrize("raw,extra,allowed,equal", [
    ("Cat", "Cut", True, True), ("Cat", "cat", False, False),
    ("C at", "Cart", True, False), ("cat", "caat", True, False),
    ("cat", "ca", False, False), ("cat", "bat!", False, False),
    ("c1t", "c2t", False, False), ("cat", "ca日t", False, False),
    ("", "a", False, False), ("�at", "�ut", False, False),
    ("cat", "cat", False, False), ("cat", "but", False, False),
])
def test_proposal_guard(raw, extra, allowed, equal):
    baseline = dict(pred=raw, truncated=False)
    assert support.proposed(baseline, extra) is allowed
    assert support.proposed(baseline, extra, equal=True) is equal
    assert support.needs_views("support_ctc", baseline, " " + extra) is allowed
    assert support.needs_views("equal_ctc", baseline, extra) is equal
    assert not support.needs_views("single_ctc", baseline, extra)
    assert not support.proposed(dict(baseline, truncated=True), extra)


def test_each_complete_reconstructed_word_votes_at_most_once():
    obs = reads(padded="cut")
    assert support.choices(obs)["support_four"] == "cut"
    obs["spaced"]["truncated"] = True
    out = support.choices(obs, "cu t")
    assert out["support_three"] == "cut" and out["support_four"] == "cat"
    obs["reverse"]["pred"] = "ut c !"
    out = support.choices(obs, "cut")
    assert out["support_three"] == "cat" and out["support_ctc"] == "cut"
    obs["right"]["truncated"] = True
    out = support.choices(obs, "cut")
    assert out["support_ctc"] == "cat" and out["gap_ctc"] == "cut"


def test_gap_is_mandatory_and_ties_do_not_support_a_change():
    for obs in (reads(gap="cot"), reads(spaced="c ot", reverse="ot c")):
        out = support.choices(obs, "cut")
        assert out["support_three"] == out["support_ctc"] == "cat"
        assert out["single_ctc"] == "cut"
    out = support.choices(reads(), "cot")
    assert out["support_four"] == "cut" and out["support_ctc"] == out["gap_ctc"] == "cat"


def test_insertions_and_shortcuts_agree_with_replay():
    obs = reads(raw="ct")
    out = support.choices(obs, "c ut")
    assert out["equal_ctc"] == "ct"
    assert out["support_ctc"] == out["support_four"] == "cut"
    assert support.needs_views("support_four", obs["raw"], None)
    obs["raw"]["truncated"] = True
    out = support.choices(obs, "cut")
    assert all(out[key] == "ct" for key in (*support.SINGLE, *support.HYBRID))
    with pytest.raises(ValueError, match="support check"):
        support.needs_views("unknown", obs["raw"], None)


class FakeContext:
    def __init__(self, raw):
        self.model = torch.nn.Identity().eval()
        self.raw = raw
        self.calls = []
        self.mismatch = False

    def prepare(self, images, task):
        self.calls.append(len(images))
        assert task == "text" and all(image.mode == "RGB" for image in images)
        grid = torch.ones((len(images), 3))
        if self.mismatch and len(images) > 1:
            grid[-1] += 1
        return dict(image_grid_thw=grid)

    def greedy(self, batch, *, limit):
        assert limit == 48 and not torch.is_grad_enabled()
        obs = reads(raw=self.raw)
        if len(batch["image_grid_thw"]) == 1:
            yield obs["raw"]
        else:
            for key in ("gap", "reverse", "left", "right", "spaced"):
                yield obs[key]


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    path = Path(__file__).resolve().parents[2] / "configs/server.yaml"
    cfg = yaml.safe_load(path.read_text())
    cfg["models"]["paddle18"]["path"] = str(tmp_path)
    image = tmp_path / "unlabelled.png"
    Image.new("L", (64, 21), "white").save(image)
    ctx = FakeContext("cat")
    ctc = SimpleNamespace(model=torch.nn.Identity().eval(), answer="cut")

    def read(rgb):
        assert rgb.mode == "RGB" and rgb.size == (64, 21)
        ctc.model(torch.ones(1))
        return ctc.answer, 0

    ctc.read = read
    monkeypatch.setattr(frozen_inference, "line_context", lambda *args: ctx)
    monkeypatch.setattr(frozen_inference, "LineCTC", lambda *args: ctc)

    def make(method):
        return frozen_inference.FrozenReader(cfg, "paddle18", "word", method, "cpu")

    return make, image, ctx, ctc


@pytest.mark.parametrize("method,raw,extra,pred,n", [
    ("single_ctc", "cat", "cot", "cot", 0),
    ("gap_ctc", "cat", "cut", "cut", 5),
    ("equal_ctc", "ct", "cut", "ct", 0),
    ("support_ctc", "ct", "cut", "cut", 5),
    ("support_ctc", "cat", "cat", "cat", 0),
    ("support_ctc", "cat", "cAt", "cat", 0),
    ("support_ctc", "cat", "cot", "cat", 5),
])
def test_reader_skips_panels_when_ineligible(runtime, method, raw, extra, pred, n):
    make, image, ctx, ctc = runtime
    ctx.raw = raw
    ctc.answer = extra
    reader = make(method)
    for _ in range(2):
        ctx.calls.clear()
        result = reader.read(image)
        assert result["pred"] == support.choices(reads(raw=raw), extra)[method] == pred
        assert result["original"] == raw and result["auxiliary"] == extra
        assert result["transformed_views"] == n
        assert result["pp6_forwards"] == 1 and result["pp6_configured"]
        assert ctx.calls == ([1, 5] if n else [1])
        assert not ctc.model._forward_hooks


def test_word_error_removes_hook(runtime):
    make, image, ctx, ctc = runtime
    ctx.mismatch = True
    with pytest.raises(ValueError, match="shared word grid"):
        make("support_ctc").read(image)
    assert not ctc.model._forward_hooks


@pytest.mark.parametrize("method", ["review", "support_three", "support_four"])
def test_frozen_word_review_and_more_votes_use_only_vlm(runtime, method):
    make, image, ctx, ctc = runtime
    result = make(method).read(image)
    assert result["method"] == ("confirmed_insert" if method == "review" else method)
    assert result["pred"] == "cut" and ctx.calls == [1, 5]
    assert not result["pp6_configured"] and not result["pp6_forwards"]

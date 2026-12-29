from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from PIL import Image

from ocr_mech.experiments.matrix import dependencies, plan
from ocr_mech.interventions import document_extent as doc
from ocr_mech.tracing import region_stop


def test_extent_declares_parent_and_retains_original_prompts():
    cfg = yaml.safe_load((Path(__file__).parents[2] / "configs/server.yaml").read_text())
    names = plan(cfg, "paddle18,paddle16,ovis", ["document_extent"])
    for steps in names.values():
        assert steps == ["baseline", "document_evidence", "document_extent"]
    spec = cfg["methods"]["document_extent"]
    assert dependencies("document_extent", spec) == ["baseline", "document_evidence"]
    assert spec["parent"] == cfg["methods"]["document_evidence"]


def test_large_expansion_requires_two_actual_stop_changes_and_free_read_agreement():
    orig = dict(pred="这段文字", at_limit=False)
    alt = "这段文字的其他部分"
    parent = dict(pred="这段文字", route="unchanged", alternate=alt)
    raw = dict(proposal=alt, verification=alt)
    for scores, accepted in [([3, -1, 1], True), ([3, 3, 0], False), ([3, -8, 2.9], False)]:
        obs = dict(raw, termination=[dict(stop=p) for p in scores])
        chosen, _ = doc.select("text", orig, parent, obs, 1.38)
        assert chosen["document_extent"] == (alt if accepted else orig["pred"])
        assert chosen["no_stop_test"] == alt
    assert doc.select("text", orig, parent, raw, 1.38)[0]["document_extent"] == orig["pred"]
    obs = dict(raw, verification="完全不同")
    assert doc.select("text", orig, parent, obs, 1.38)[1] == "extent_disagreement"
    assert not doc.expansion(orig["pred"], "另一张照片的其他部分")


def test_two_plausible_but_different_transcripts_cannot_rescue_a_loop():
    orig = dict(pred="甲乙" * 10, at_limit=True)
    parent = dict(pred=orig["pred"])
    for text, accepted in [("本行文字", True), ("另一段话", False)]:
        obs = dict(proposal="本行文字", verification=text)
        choices, reason = doc.select("text", orig, parent, obs, 1.38)
        assert choices["grid_retry"] == "本行文字"
        assert (choices["document_extent"] == "本行文字") == accepted
        assert reason == ("retry" if accepted else "extent_disagreement")


def test_confirmation_control_and_medoid_do_not_use_the_same_decision_rule():
    orig = dict(pred="aXbc", at_limit=False)
    parent = dict(route="grid", pred="aYbc")
    obs = dict(proposal="aYbc", verification="aZbc")
    out, _ = doc.select("text", orig, parent, obs, 1.38)
    assert out["document_extent"] == out["grid_medoid"] == orig["pred"]
    out, _ = doc.select(
        "text", orig, dict(pred="aXbc"), dict(obs, verification="aYbc"), 1.38
    )
    assert out["document_extent"] == out["grid_medoid"] == "aYbc"
    assert out["confirm_only"] == orig["pred"]


def test_review_never_redecodes_an_unchanged_primary_or_structural_decision():
    orig = dict(pred="old", n_tokens=1, at_limit=False)
    primary = dict(pred="new", n_tokens=2, route="caption")
    result = doc.review_region(None, pytest.fail, None, "table", orig, primary, 32, grid={"margin": 1.38})
    assert result[:2] == ("new", 2)
    assert result[2]["observation"] == {}


def test_retains_the_original_history_for_all_three_region_probes(monkeypatch):
    original = dict(pred="abcd", n_tokens=2, at_limit=False, token_ids=[6, 2])
    parent = dict(pred="abcd", n_tokens=2, alternate="abcdefg", alternate_tokens=3)
    adapter = SimpleNamespace(
        tok=SimpleNamespace(eos_token_id=5, decode=lambda t, **kw: "abcd"),
        kwargs={},
        processor=SimpleNamespace(
            image_processor=SimpleNamespace(size=dict(shortest_edge=20, longest_edge=50000))
        ),
        prepare=lambda im, r: im.size,
    )
    hits = []

    def stop(adapter, size, history):
        assert history == [6, 2]
        hits.append(size)
        return dict(stop=4 if len(hits) == 1 else -3)

    monkeypatch.setattr(doc, "region_stop", stop)
    grid = dict(scale=1.55, verify=1.25, area=40000, cap=64, margin=1.38)
    image = Image.new("RGB", (120, 42))
    decodes = []

    def verify(batch, *args):
        decodes.append(batch)
        return "abcdefg", 3, {}

    result = doc.review_region(adapter, verify, image, "text", original, parent, 30, grid=grid)
    assert len(set(hits)) == 3 and decodes == [hits[-1]]
    assert result[:2] == ("abcdefg", 3) and result[2]["reason"] == "expanded"


def test_endpoint_probe_aggregates_all_eos_ids_and_checks_multimodal_positions(monkeypatch):
    class LM:
        def embed_tokens(self, ids):
            return ids.view(1, 2, 1).float()

        def __call__(self, **kw):
            assert kw["inputs_embeds"][0, :, 0].tolist() == [1, 1, 6, 2]
            assert kw["position_ids"][0, 0].tolist() == [2, 3, 4, 5]
            assert kw["attention_mask"].all()
            return SimpleNamespace(last_hidden_state=kw["inputs_embeds"])

    reading = SimpleNamespace(
        emb=torch.ones(1, 2, 1),
        pos=torch.tensor([[[2, 3]]]),
        lm=LM(),
        head=lambda h: torch.tensor([1.0, 2.0, 3.0]),
        grid=(1, 2),
    )
    monkeypatch.setattr(region_stop, "Reading", lambda *args: reading)
    model = SimpleNamespace(config=SimpleNamespace(eos_token_id=1))
    adapter = SimpleNamespace(model=model, tok=SimpleNamespace(eos_token_id=2))
    result = region_stop.region_stop(adapter, None, [6, 2])
    assert result["greedy_stop"]
    assert result["stop"] == pytest.approx(torch.logsumexp(torch.tensor([2.0, 3.0]), 0).item() - 1)

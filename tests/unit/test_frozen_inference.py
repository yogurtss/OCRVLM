from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from PIL import Image

from ocr_mech.experiments import frozen_inference as inference


@pytest.fixture
def config(tmp_path):
    path = Path(__file__).resolve().parents[2] / "configs/server.yaml"
    cfg = yaml.safe_load(path.read_text())
    cfg["models"]["paddle18"]["path"] = str(tmp_path)
    return {k: cfg[k] for k in ("models", "methods", "optional_methods", "runtime")}


class DummyDecoder:
    def __init__(self, cfg, spec, device):
        self.adapter = SimpleNamespace(model=torch.nn.Identity().eval())
        self.calls = []
        self.fail = False

    def predict(self, path, row, method, cache):
        assert row == dict(task="text", sample_id="crop", source="unknown", quadrant="unknown")
        self.calls.append((method, tuple(cache)))
        if method in ("filtered_fields", "document_evidence"):
            self.line_ctc.model(torch.ones(1))
        if self.fail:
            raise RuntimeError("test failure")
        return dict(pred=method, at_limit=False, masked_input=True)


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setattr(inference, "Decoder", DummyDecoder)
    monkeypatch.setattr(
        inference, "LineCTC", lambda *args: SimpleNamespace(model=torch.nn.Identity().eval())
    )


def test_single_forward_never_decodes_the_full_image_as_a_control(config, fake):
    reader = inference.FrozenReader(config, "paddle18", "line", "line_prefilter", "cpu")
    first, second = [reader.read(Path(x)) for x in ("cache1", "cache2")]
    assert reader.decoder.calls == [("line_prefilter", ()), ("line_prefilter", ())]
    assert first == second
    assert "original" not in first
    assert not first["pp6_configured"] and first["pp6_forwards"] == 0
    assert first["trace"]["line_prefilter"]["masked_input"]


def test_hybrid_counts_per_image_and_removes_hook_on_error(config, fake):
    reader = inference.FrozenReader(config, "paddle18", "line", "filtered_fields", "cpu")
    net = reader.decoder.line_ctc.model
    for _ in range(2):
        result = reader.read(Path("crop"))
        assert result["pp6_forwards"] == 1 and result["pp6_configured"]
        assert not net._forward_hooks
    assert reader.decoder.calls == [
        ("line_prefilter", ()), ("filtered_fields", ("line_prefilter",))
    ] * 2
    reader.decoder.fail = True
    with pytest.raises(RuntimeError, match="test failure"):
        reader.read(Path("crop"))
    assert not net._forward_hooks


def test_paragraph_all_dependencies_once(tmp_path, config, fake):
    path = tmp_path / "test.bmp"
    Image.new("RGB", (30, 12), "white").save(path)
    reader = inference.FrozenReader(config, "paddle18", "paragraph", "paragraph_scope", "cpu")
    assert reader.steps == ["baseline", "document_evidence", "document_extent", "paragraph_coverage"]
    result = reader.read(path)
    assert result["original"] == "baseline"
    assert result["pred"] == "paragraph_coverage"
    assert result["pp6_forwards"] == 1


@pytest.mark.parametrize("scope,method", [
    ("paragraph", "clipped_line"), ("line", "confirmed"), ("table", "line_prefilter"),
    ("formula", "paragraph_scope"), ("word", "document_guard"), ("unknown", "baseline"),
])
def test_incompatible_request_rejected_before_loading(scope, method, config):
    with pytest.raises(ValueError, match="Invalid scope"):
        inference.FrozenReader(config, "paddle18", scope, method, "cpu")


def test_word_has_no_lookup_or_external_reader(tmp_path, config, fake, monkeypatch):
    image = tmp_path / "unlabelled.png"
    Image.new("L", (30, 12), "white").save(image)
    ctx = SimpleNamespace(model=torch.nn.Identity().eval())
    monkeypatch.setattr(inference, "line_context", lambda *args: ctx)

    def observe(context, rgb, *, limit):
        assert context is ctx and limit == 48 and rgb.mode == "RGB"
        return {
            key: dict(pred=text, truncated=False)
            for key, text in dict(raw="cat", gap="cut", left="c", right="ut", reverse="ut c",
                                  spaced="c u t").items()
        }

    monkeypatch.setattr(inference.word_repair, "observe", observe)
    result = inference.FrozenReader(config, "paddle18", "word", "confirmed", "cpu").read(image)
    assert (result["original"], result["pred"], result["pp6_forwards"]) == ("cat", "cut", 0)


def test_prevents_accidental_unfrozen_adapter(config, monkeypatch):
    ctx = SimpleNamespace(model=torch.nn.Linear(1, 1).eval())
    monkeypatch.setattr(inference, "line_context", lambda *args: ctx)
    with pytest.raises(ValueError, match="frozen"):
        inference.FrozenReader(config, "paddle18", "word", "baseline", "cpu")


@pytest.mark.parametrize("model", ["paddle18", "paddle16", "ovis"])
def test_all_explicit_modes_resolve_for_each_frozen_model(config, model, fake):
    for scope, methods in inference.METHODS.items():
        for method in methods:
            assert inference.steps(config, model, scope, method)
            if scope != "word":
                reader = inference.FrozenReader(config, model, scope, method, "cpu")
                if scope in ("table", "formula"):
                    assert reader.root is None

@pytest.mark.parametrize("method,expected", [
    ("printed_agreement", ["baseline", "printed_agreement"]),
    ("edge_only", ["baseline", "document_evidence"]),
    ("edge_extent", ["baseline", "document_evidence", "document_extent"]),
])
def test_paragraph_only_requested_checks(method, expected, config, fake, tmp_path):
    path = tmp_path / "crop.png"
    Image.new("RGB", (52, 20), "white").save(path)
    reader = inference.FrozenReader(config, "paddle18", "paragraph", method, "cpu")
    assert reader.steps == expected and reader.root
    result = reader.read(path)
    assert result["original"] == "baseline"
    assert result["pred"] == ("baseline" if method == "edge_only" else expected[-1])


@pytest.mark.parametrize("route", ["grid", "extent", "caption"])
def test_table_preservation_only_intercepts_grid_changes(route, config, fake, monkeypatch):
    reader = inference.FrozenReader(
        config, "paddle18", "table", "document_extent_preserve", "cpu"
    )

    def predict(path, row, method, cache):
        assert row["task"] == "table"
        text = "5" if method == "baseline" else "2"
        return dict(pred=f"<table><tr><td>{text}</td></tr></table>", route=route)

    monkeypatch.setattr(reader.decoder, "predict", predict)
    assert reader.steps == ["baseline", "document_evidence", "document_extent"]
    result = reader.read(Path("crop"))
    assert (result["original"] == result["pred"]) == (route != "caption")
    assert ("table_checks" in result["trace"]) == (route != "caption")
    assert result["pp6_forwards"] == 0


@pytest.mark.parametrize("method,third,pred", [
    ("protected", False, "xyz"),
    ("independent_grid", False, "xzz"),
    ("third_positive", False, "xzz"),
    ("midpoint", False, "xyz"),
    ("third_equal", True, "xzz"),
    ("third_confirmed", True, "xzz"),
    ("local_b", False, "xzz"),
    ("local_bc", True, "xzz"),
    ("local_letters", True, "xzz"),
])
def test_reuse_judge_without_generating_an_unneeded_third_reading(
    config, fake, monkeypatch, method, third, pred
):
    reader = inference.FrozenReader(config, "paddle18", "formula", method, "cpu")
    calls = []

    def predict(path, row, key, cache):
        assert row["task"] == "formula"
        calls.append(key)
        return {
            "baseline": dict(pred="xyz"),
            "document_evidence": dict(
                pred="xyz", route="unchanged", alternate="xzz", grid_attempt=True,
                preferences=[-1.0, 4.0, 2.0], native_ids=True
            ),
            "document_extent": dict(
                pred="xyz", observation=dict(proposal="xzz", verification="xzz")
            ),
        }[key]

    monkeypatch.setattr(reader.decoder, "predict", predict)
    result = reader.read(Path("crop"))
    assert result["original"] == "xyz" and result["pred"] == pred
    assert calls == ["baseline", "document_evidence"] + (["document_extent"] if third else [])
    assert result["pp6_forwards"] == 0


@pytest.mark.parametrize("gap,parts,skipped,n_views,expected", [
    ("horse", "horse", False, 0, "horse"),
    ("house", "house", True, 0, "horse"),
    ("house", "house", False, 9, "house"),
    ("house", "horse", False, 9, "horse"),
])
def test_aligned_words_require_an_eligible_change_and_count_views(
    tmp_path, config, monkeypatch, gap, parts, skipped, n_views, expected
):
    path = tmp_path / "word.png"
    Image.new("L", (60, 22), "white").save(path)
    ctx = SimpleNamespace(model=torch.nn.Identity().eval())
    monkeypatch.setattr(inference, "line_context", lambda *args: ctx)
    reads = {k: dict(pred=v, truncated=False) for k, v in dict(
        raw="horse", gap=gap, left=parts[:2], right=parts[2:], reverse="rse ho",
        spaced="h o u s e"
    ).items()}
    monkeypatch.setattr(inference.word_repair, "observe", lambda *a, **kw: reads)
    calls = []

    def observe(context, image, pair):
        assert context is ctx and image.mode == "RGB"
        calls.append(pair)
        if skipped:
            return dict(skipped="box")
        scores = {k: [[3.0] * 3, [-1.0] * 3, [2.0] * 3]
                  for k in ("literal", "cut0", "cut1", "space0", "space1")}
        return dict(scores=scores)

    monkeypatch.setattr(inference.aligned_words, "observe", observe)
    for method in inference.ALIGNED:
        reader = inference.FrozenReader(config, "paddle16", "word", method, "cpu")
        result = reader.read(path)
        assert result["original"] == "horse" and result["pp6_forwards"] == 0
        assert (result["transformed_views"], result["verification_views"]) == (5, n_views)
        assert result["pred"] == ("house" if method == "aligned_local" and n_views else expected)
    assert calls == ([("horse", "house")] * 2 if gap == "house" else [])


def test_prefix_method_requests_no_auxiliary_reader(tmp_path, config, fake, monkeypatch):
    path = tmp_path / "crop.png"
    Image.new("RGB", (36, 18), "white").save(path)
    reader = inference.FrozenReader(config, "paddle18", "paragraph", "paragraph_prefix", "cpu")
    assert not reader.root
    monkeypatch.setattr(reader.decoder, "decode", lambda *a: None, raising=False)
    seen = []

    def single(adapter, decode, image, raw, limit, *, scale, area):
        seen.append((image.size, raw["pred"], limit, scale, area))
        return "more", dict(attempted=True, accepted=True)

    monkeypatch.setattr(inference.paragraph_prefix, "single", single)
    assert reader.steps == ["baseline"]
    result = reader.read(path)
    assert seen == [((36, 18), "baseline", 512, 2.0, 1003520)]
    assert result["pred"] == "more" and result["pp6_forwards"] == 0
    assert result["trace"]["prefix"]["accepted"]
    hybrid = inference.FrozenReader(config, "paddle18", "paragraph", "prefix_recovery", "cpu")
    assert hybrid.steps == ["baseline", "document_evidence", "paragraph_coverage"] and hybrid.root


def test_line_projection_uses_native_generation_only(tmp_path, config, fake, monkeypatch):
    path = tmp_path / "line.png"
    Image.new("RGB", (80, 32)).save(path)
    reader = inference.FrozenReader(config, "paddle18", "line", "local_line", "cpu")
    reader.decoder.cfg = config
    reader.decoder.adapter.arch = "paddle"
    reader.decoder.adapter.device = "cpu"
    monkeypatch.setattr(inference, "line_context", lambda *args, **kwargs: "local")
    monkeypatch.setattr(
        inference.local_line, "read_line",
        lambda ctx, image, limit: dict(pred=ctx, ids=[5], masked_input=True, truncated=False),
    )
    result = reader.read(path)
    assert result["pred"] == "local" and result["pp6_forwards"] == 0
    assert "original" not in result and not reader.decoder.calls


def test_block_check_has_required_branches(config, fake):
    reader = inference.FrozenReader(config, "paddle18", "paragraph", "block_check", "cpu")
    assert set(reader.steps) == {"baseline", "document_evidence", "document_extent",
                                 "paragraph_coverage", "printed_agreement"}
    assert reader.root and reader.steps.index("document_extent") > reader.steps.index("document_evidence")

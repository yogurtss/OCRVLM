import pytest
import torch
from PIL import Image

from ocr_mech.experiments.frozen_inference import FrozenReader, steps
from ocr_mech.interventions import scope_review


def read(text):
    return dict(pred=text, at_limit=False)


def test_coverage_precedes_boundary_and_spelling(monkeypatch):
    def fail(*args):
        raise AssertionError("Should have accepted the verified larger extent")

    monkeypatch.setattr(scope_review.paragraph_edge, "choices", fail)
    raw = read("a word")
    value, route = scope_review.paragraph(None, raw, raw, read("a word plus"), read("a ward"))
    assert (value, route) == ("a word plus", "coverage")


def test_confirmed_edge_keeps_body_without_spelling_overlay(monkeypatch):
    monkeypatch.setattr(
        scope_review.paragraph_edge, "choices",
        lambda *args: ({"edge_only": "word"}, "drop_top"),
    )
    raw = read("extra\nword")
    assert scope_review.paragraph(None, raw, raw, raw, read("extra\nward")) == ("word", "drop_top")


def test_last_resort_only_accepts_equal_length_spelling():
    raw = read("word")
    image = Image.new("RGB", (74, 30), "white")
    assert scope_review.paragraph(image, raw, raw, raw, read("ward")) == ("ward", "spelling")
    assert scope_review.paragraph(image, raw, raw, raw, raw) == ("word", "original")
    with pytest.raises(ValueError, match="length"):
        scope_review.paragraph(image, raw, raw, raw, read("words"))


def test_formula_only_checks_grid_and_not_primary_edits():
    raw, new = read("1234"), read("1 2 3 4")
    assert scope_review.formula(raw, dict(new, route="grid")) == "1234"
    assert scope_review.formula(raw, dict(new, route="caption")) == "1 2 3 4"


def test_review_resolves_by_requested_extent_before_inference(tmp_path, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace
    import yaml
    import ocr_mech.experiments.frozen_inference as runner

    cfg = yaml.safe_load((Path(__file__).resolve().parents[2] / "configs/server.yaml").read_text())
    cfg["models"]["paddle16"]["path"] = str(tmp_path)
    for scope, name in scope_review.METHODS.items():
        assert steps(cfg, "paddle16", scope, "review") == steps(cfg, "paddle16", scope, name)
    fake = SimpleNamespace(adapter=SimpleNamespace(model=torch.nn.Identity().eval()))
    fake.predict = lambda path, row, key, cache: read("ward" if key == "printed_agreement" else "word")
    monkeypatch.setattr(runner, "Decoder", lambda *args: fake)
    monkeypatch.setattr(runner, "LineCTC", lambda *args: SimpleNamespace(model=fake.adapter.model))
    path = tmp_path / "sample.png"
    Image.new("RGB", (80, 20), "white").save(path)
    reader = FrozenReader(cfg, "paddle16", "paragraph", "review", "cpu")
    assert reader.steps == ["baseline", "document_evidence", "paragraph_coverage", "printed_agreement"]
    outcome = reader.read(path)
    assert outcome["pred"] == "ward" and outcome["trace"]["accepted"] == "spelling"
    assert outcome["method"] == "paragraph_review" and outcome["requested"] == "review"

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ocr_mech.metrics import text_retention as rules


def test_small_terminal_loss_needs_agreeing_lines():
    original = "行文到此，\n还有尾句。"
    short = "行文到此"
    assert rules.suspect(original, short) == "edge"
    assert rules.choose(original, short, ["行 文 到 此", "还有尾句"]) == dict(
        pred=original, risk="edge", reverted=True, extra=2)
    assert rules.choose(original, short, ["行 文 到 此", "还有"])["pred"] == short
    assert not rules.choose(original, short, [], "length_only")["reverted"]
    assert rules.choose(original, short, [], "always_revert")["reverted"]
    assert rules.choose(original, "还有尾句", [original])["reverted"]


def test_shortening_a_loop_can_be_desirable():
    loop = "重复"*14
    assert rules.suspect(loop, "重复") == "collapse"
    assert not rules.choose(loop, "重复", ["重复"])["reverted"]
    assert rules.choose(loop, "紫色", ["还有很多内容"])["reverted"]
    assert not rules.choose(loop, "紫色", ["正好四字"])["reverted"]
    assert rules.choose("valid", " \n", [])["pred"] == "valid"


def test_both_ends_are_required_and_raw_must_cover_half():
    assert rules.suspect("four", "xy FOUR z") == "overhang"
    assert rules.choose("four", "xy FOUR z", [])["pred"] == "four"
    assert not rules.choose("four", "xy FOUR z", ["xY fourz"])["reverted"]
    for old, new in [("one", "two"), ("one", "xyz one"), ("one", "one two"),
                     ("one", "Hi one world"), ("", "gain"), ("a", "A. ")]:
        assert rules.suspect(old, new) is None
        assert rules.choose(old, new, ["unused"])["extra"] == 0
    with pytest.raises(ValueError):
        rules.choose("a", "b", [], "unknown")


def test_simple_alternative_is_explicit():
    assert rules.choose("three", "tree", ["three"], "nearer")["reverted"]
    assert not rules.choose("three", "tree", ["three"])["reverted"]
    assert not rules.choose("four", "five", [], "nearer")["reverted"]


def test_strip_check_cleans_up_on_exception_and_counts_forwards(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/"scripts"))
    import read_text_retention as live

    model = torch.nn.Identity()
    aux = SimpleNamespace(model=model, read=lambda p: (model(p), None))
    monkeypatch.setattr(live.printed_words, "panels", lambda image: [(0, 0, p) for p in image])
    assert live.read_lines(aux, ["a", "b"]) == ["a", "b"]
    assert not model._forward_hooks
    aux.read = lambda p: None
    with pytest.raises(TypeError):
        live.read_lines(aux, ["a"])
    assert not model._forward_hooks
    aux.read = lambda p: (p, None)
    with pytest.raises(ValueError):
        live.read_lines(aux, ["a"])
    assert not model._forward_hooks

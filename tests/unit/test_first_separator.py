import pytest
import torch

from ocr_mech.metrics.first_separator import continuation, count, summarize
from ocr_mech.tracing.first_separator import Separator, intervene


def test_one_step_skips_the_first_winning_separator_but_all_later_steps_are_free():
    head = torch.nn.Identity()
    scores = torch.tensor([[[1., 4., 3., 2., 0.]]])
    change = Separator([1, 2, 3, 4], "once")
    with intervene(head, change):
        assert head(scores.flip(-1)).argmax().item() == 4
        assert head(scores).argmax().item() == 1
    assert change.edited == [0]
    assert not head._forward_hooks
    assert torch.isfinite(scores).all()


def test_replacement_waits_for_a_separator_and_removes_only_three_ids():
    head = torch.nn.Identity()
    scores = torch.tensor([[[1., 4., 3., 2., 0.]]])
    first = torch.tensor([[[7., 4., 3., 2., 0.]]])
    change = Separator([1, 2, 3, 4], "always")
    with intervene(head, change):
        assert head(first) is first
        assert head(scores)[0, 0].tolist() == [1., -torch.inf, -torch.inf, -torch.inf, 0.]
        assert head(scores).argmax() == 0
    assert change.edited == [1, 2]


@pytest.mark.parametrize("mode,target", [("bar", 1), ("dot", 4)])
def test_single_prefix_no_later_constraint_and_hook_cleanup_on_error(mode, target):
    head = torch.nn.Identity()
    scores = torch.tensor([[[8., 4., 3., 2., 0.]]])
    with pytest.raises(ValueError, match="one next token"):
        with intervene(head, Separator([1, 2, 3, 4], mode)):
            assert head(scores).argmax() == target
            assert head(scores) is scores
            head(scores.repeat(2, 1, 1))
    assert not head._forward_hooks


def _obs():
    clean = "今天天气很好"
    marks = "今|天|天|气｜很好"
    data = {}
    for view in ("original", "masked"):
        for which in ("replay", "bar", "dot"):
            text = marks if view == "masked" and which != "dot" else clean
            data[view + "_" + which] = dict(pred=text, ids=[1], edited=[])
    for treatment in ("once", "always"):
        data[treatment] = dict(pred=clean, ids=[2], edited=[0])
    return dict(reads=data)


def test_serial_measure_uses_the_suffix_and_paired_difference_in_differences():
    assert count("今|天|天|气|好")["serial"] == 0
    assert count("今|天|天|气好呀")["serial"] == 0
    assert count("今|天|天|气｜好呀")["serial"] == 1
    v = {r["method"]: r for r in continuation([_obs()]) if r["outcome"] == "serial"}
    assert v["original_contrast"]["mean"] == 0
    assert v["masked_contrast"]["mean"] == 1
    assert v["interaction"]["mean"] == 1
    assert not list(continuation([]))


def test_aggregate_keeps_unmasked_images_and_separately_counts_replays():
    text = "今天天气很好"
    rows = [dict(sample_id=k, gt=text, task="text", group_id=k, source="viscgec")
            for k in ("a", "b")]
    original = {k: dict(pred=text, token_ids=[1]) for k in ("a", "b")}
    filtered = {"a": dict(pred="今|天|天|气｜很好", token_ids=[3], masked_input=True),
                "b": dict(pred=text, token_ids=[1], masked_input=False)}
    table = list(summarize(rows, original, filtered, {"a": _obs()}, {"a"}))
    a = [r for r in table if r.get("reference") == "native_replay" and r["method"] == "once"][0]
    assert a["n"] == 2 and a["serial"] == 0 and a["masked_drift"] == 1
    assert a["wins"] == a["rescued"] == 1
    assert a["net_edits_saved"] == 4
    with pytest.raises(ValueError, match="Missing masked"):
        list(summarize(rows, original, filtered, {}, set()))
    filtered["a"] = filtered["b"]
    no_edits = list(summarize(rows, original, filtered, {}, set()))
    assert all(r["panel"] == "reading" and r["exposed"] == 0 for r in no_edits)

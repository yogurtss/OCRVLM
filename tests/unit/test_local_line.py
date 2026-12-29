from types import SimpleNamespace

from PIL import Image
import pytest
import torch

from ocr_mech.interventions import local_line
from ocr_mech.metrics.local_line import summarize, trace


def test_grid_can_veto_an_otherwise_active_mask(monkeypatch):
    original = Image.new("RGB", (100, 30))
    changed = Image.new("RGB", original.size, "white")
    monkeypatch.setattr(local_line, "prepare_line",
                        lambda image: (changed, dict(masked_input=True, reason="clipped")))
    monkeypatch.setattr(local_line, "detect", lambda image: image is original)
    output, info = local_line.views(original)
    assert output is original and info == {"masked_input": False, "reason": "grid"}


def test_unmasked_uses_one_native_generation(monkeypatch):
    original = Image.new("RGB", (200, 40), "white")
    seen = []

    def native(ctx, batch, limit):
        seen.append((batch, limit))
        return dict(pred="保留", ids=[12], truncated=False)

    monkeypatch.setattr(local_line.local_sites, "native", native)
    ctx = SimpleNamespace(prepare=lambda images, task: (images, task))
    assert local_line.read_line(ctx, original, 12)["pred"] == "保留"
    assert seen == [(([original], "text"), 12)]


@pytest.mark.parametrize("controls", (True, False))
def test_masked_decodes_local_only_in_deployment(monkeypatch, controls):
    a = torch.zeros(4, 3)
    b = a.clone()
    b[1:3, 0] = torch.tensor([3, 5])
    x = dict(attention_mask=torch.ones(1, 4))
    monkeypatch.setattr(
        local_line.local_sites, "partition",
        lambda *args: (x, None, a, b, None, torch.tensor([1]), torch.tensor([2])),
    )
    seen = []

    def transcribe(ctx, state, pos, mask, limit):
        assert mask is x["attention_mask"] and limit == 32
        seen.append(state[:, 0].tolist())
        return seen[-1]

    monkeypatch.setattr(local_line.local_sites, "transcribe", transcribe)
    outputs = local_line.mix(None, None, None, {}, 32, controls=controls)
    assert outputs["reads"]["local"] == [0, 3, 0, 0]
    assert len(seen) == (4 if controls else 1)
    if controls:
        assert outputs["reads"]["context"] == [0, 0, 5, 0]
        assert outputs["reads"]["original"] == [0] * 4
        assert outputs["reads"]["masked"] == [0, 3, 5, 0]


def test_all_samples_include_non_triggers_and_replays_count_id_drift():
    rows = [
        dict(source="casia_hwdb2", task="text", sample_id=k, group_id=k, gt="甲乙")
        for k in "12"
    ]
    base = {k: dict(pred="甲乙", token_ids=[3], at_limit=False) for k in "12"}
    control = {k: dict(base[k], masked_input=k == "1") for k in "12"}
    control["1"].update(pred="乙", token_ids=[4])
    before = trace(base["1"])
    after = trace(control["1"])
    edits = {"1": dict(reads=dict(original=dict(before, ids=[2, 1]), masked=after,
                                  local=before, context=after))}
    rows_out = list(summarize(rows, base, control, edits))
    got = [r for r in rows_out if r["method"] == "local_line" and r["reference"] == "grid_line"]
    assert [r["n"] for r in got] == [2, 1]
    assert all(r["rescued"] == 1 and r["original_drift"] == 1 for r in got)
    assert all(r["masks"] == 1 and r["masked_drift"] == 0 for r in got)
    for bad in ({}, dict(edits, other=after)):
        with pytest.raises(ValueError, match="partial edit"):
            list(summarize(rows, base, control, bad))


def test_no_trigger_has_no_invented_conditional_score():
    rows = [dict(source="viscgec", task="text", sample_id="a", group_id="g", gt="人")]
    base = {"a": dict(pred="入", token_ids=[1], at_limit=True)}
    control = {"a": dict(base["a"], masked_input=False)}
    items = list(summarize(rows, base, control, {}))
    assert items and all(r["subset"] == "all" and r["changed"] == 0 for r in items)
    assert all(r["cer"] == 1 and r["masks"] == 0 for r in items)

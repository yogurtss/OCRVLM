from types import SimpleNamespace

import pytest
import torch

from ocr_mech.data.edge_position import NAMES
from ocr_mech.experiments.prompt_transfer import truncate
from ocr_mech.metrics.edge_position import summarize
from ocr_mech.metrics.prompt_transfer import report
from ocr_mech.tracing.prompt_transfer import add_observation, contrast, shifted, sites


def cache(offset):
    initial = torch.zeros(1, 2, 8, 6)
    initial[..., 6:, :] = offset * torch.arange(6)
    return SimpleNamespace(
        layers=[
            SimpleNamespace(keys=initial, values=initial * -2),
            SimpleNamespace(
                recurrent_states={0: torch.ones(1, 3, 6, 3, dtype=torch.float32) * offset},
                conv_states={0: torch.ones(1, 6, 4) * offset},
            ),
        ],
    )


def test_prompt_transfer_does_not_touch_image_keys_or_prior_state():
    layout = {"begin": 2, "stop": 6}
    source, recipient = cache(2), cache(1)
    direction, error = contrast(source, recipient, layout)
    assert error == 0
    assert set(direction) == {"keys.0", "values.0", "memory.1.conv_states.0", "memory.1.recurrent_states.0"}
    total = {}
    add_observation(total, direction)
    add_observation(total, direction)
    assert all(torch.equal(total[k], 2 * v) for k, v in direction.items())
    recipient.layers[0].keys[..., 2:6, :] = 55
    result = shifted(recipient, layout, direction, "positive")
    target = dict(sites(source, 6))
    for name, tensor in sites(result, 6):
        assert torch.equal(tensor, target[name])
    assert (result.layers[0].keys[..., 2:6, :] == 55).all()
    assert recipient.layers[1].conv_states[0].max() == 1.0
    assert recipient.layers[0].keys[..., -1, :].max() == 5


def test_direction_modes_control_sign_group_and_norm():
    layout = dict(begin=1, stop=6)
    source, recipient = cache(2), cache(0)
    delta, _ = contrast(source, recipient, layout)
    for mode in ("keys", "values", "prompt", "memory", "reverse", "roll", "identity", "none"):
        output = shifted(recipient, layout, delta, mode)
        for key, data in sites(output, 6):
            group = key.split(".")[0]
            if mode == "reverse":
                assert torch.equal(data, -delta[key])
            elif mode == "roll":
                assert torch.allclose(data.norm(), delta[key].norm())
            elif mode == group or (mode == "prompt" and group != "memory"):
                assert torch.equal(data, delta[key])
            else:
                assert not data.count_nonzero()
    with pytest.raises(ValueError):
        shifted(recipient, layout, delta, "invalid")
    with pytest.raises(ValueError):
        shifted(recipient, {"stop": 5}, delta, "positive")
    with pytest.raises(ValueError):
        add_observation(delta, {"a": torch.zeros(3)})


def test_application_only_truncates_at_a_crossing_with_a_long_enough_suffix():
    text = "一二三四五六七八九"
    tok = SimpleNamespace(decode=lambda ids, **kw: text[: len(ids)])
    row = dict(ids=list(range(9)), pred=text, truncated=False)
    before = [-1] * 9
    after = [2] + [-1] * 4 + [0.3] + [-1] * 3
    assert truncate(tok, row, before, after) == text[:6]
    assert truncate(tok, row, before, before) == text
    assert truncate(tok, dict(row, truncated=True), before, after) == text
    with pytest.raises(ValueError):
        truncate(tok, row, [], after)


def test_unfinished_control_contributes_to_onset_but_has_no_native_endpoint():
    records, pairs = [], []
    for j in range(2):
        trials, annotation = {}, {}
        for key in NAMES:
            common = dict(start=1, end=2, argmax_start=True, argmax_stop=False)
            trial = dict(
                common, ids=[1], pred="x", onset_matches=True, prefix_matches=True, truncated=False
            )
            if j:
                trial.update(truncated=True, end=None, argmax_stop=None, prefix_matches=None)
            trials[key], annotation[key] = trial, common
        records.append(dict(target=j, donor=j + 2, trials=trials, annotated=annotation))
        pairs.append((dict(sample_id=j, gt="x"), dict(sample_id=j + 2, gt="y")))
    results = list(summarize(records, pairs, "test"))
    for row in results:
        assert row["attempted"] == 2
        missing = row["history"] == "trials" and row["test"] == "end"
        assert row["n"] == (1 if missing else 2)
        if row["condition"] != "contrast":
            assert row["truncated_all"] == 1


def test_double_line_keeps_second_text_in_the_scoring_target():
    pair = (dict(sample_id=1, gt="a"), dict(sample_id=2, gt="bcde"))
    record = dict(
        predictions={"baseline": "abcde", "positive": "a", "bias": "abcde"},
        end={"none": 2.0, "positive": 3.0},
        internal_peak={},
        prefix_error=0,
        drift=0,
        identity=0,
    )
    rows = list(report("test", [dict(target=1, donor=2, trials={"full": record})], [pair], 0))
    actual = next(r for r in rows if r["mode"] == "positive" and r["site"] == "replay")
    assert actual["edits"] == 4 and actual["harmed"] == 1

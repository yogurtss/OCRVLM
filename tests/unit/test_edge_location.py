from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ocr_mech.metrics.dataset_scores import paired_ci
from ocr_mech.metrics.edge_location import contrasts, effects, resample, summarize
from ocr_mech.tracing.edge_location import changes, score
from ocr_mech.tracing.stop_probe import stop_odds


@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("reverse", [False, True])
def test_updates_move_without_mirroring_or_changing_energy(count, reverse):
    grid = torch.arange(2, 14).reshape(4, 3)
    original = torch.randn(16, 9)
    other = original.clone()
    other[grid[:2]] += torch.arange(54).reshape(2, 3, 9)
    other[grid[2:]] -= 0.2
    keep = original.clone(), other.clone()
    v, energy = changes(original, other, grid, count, reverse)
    a, b = (other, original) if reverse else (original, other)
    assert torch.equal(v["identity"], a) and torch.equal(v["reference"], a)
    assert all(torch.equal(x, y) for x, y in zip(keep, (original, other)))
    assert len(v) == 12 and len(energy["ratios"]) == 8
    assert list(energy["ratios"].values()) == pytest.approx([1] * 8, abs=1e-5)
    start, end = grid[:count].flatten(), grid[-count:].flatten()
    assert torch.equal(v["raw_t"][start], b[start])
    assert torch.equal(v["raw_b"][end], b[end])
    assert torch.equal(v["matched_tb"][start], a[start])
    assert torch.equal(v["matched_bt"][end], a[end])
    assert torch.allclose(v["matched_tb"][end] - a[end],
                          v["matched_tt"][start] - a[start], atol=5e-6)
    assert torch.allclose(v["rolled_bt"][start] - a[start],
                          (b[end] - a[end]).roll(3, 1), atol=5e-6)
    for changed in v.values():
        assert torch.equal(changed[:2], a[:2]) and torch.equal(changed[-2:], a[-2:])


def test_invalid_edge_patch_is_rejected():
    x, y = torch.zeros(10, 2), torch.ones(10, 2)
    grid = torch.arange(8).reshape(4, 2)
    for n in (0, 3):
        with pytest.raises(ValueError, match="grid"):
            changes(x, y, grid, n, False)
    with pytest.raises(ValueError, match="empty"):
        changes(x, x, grid, 2, True)


def test_two_by_two_decomposition_and_query_order():
    assert effects(1, 1, -1, -1) == dict(source=2, placement=0, diagonal=2, interaction=0)
    assert effects(1, -1, 1, -1) == dict(source=0, placement=2, diagonal=2, interaction=0)
    example = effects(-0.75, 2, -3, 1)
    assert example["source"] + example["placement"] == example["diagonal"]
    assert example["interaction"] == 0.625


def fake_read(count, reverse, factor=1):
    def odds(v):
        return dict(start=v, mid=v / 3, end=-v)

    results = dict(reference=odds(0), hide_top=odds(2), hide_bottom=odds(-1))
    for name in ("raw_t", "raw_b", "matched_tt", "matched_tb", "matched_bt", "matched_bb",
                 "rolled_tt", "rolled_tb", "rolled_bt", "rolled_bb"):
        multiplier = 0.25 if name.startswith("rolled") else 1
        change = 1 if name.endswith("t") else -1
        results[name] = odds(change * multiplier * factor * (-1 if reverse else 1))
    return dict(
        count=count, reverse=reverse, result=results, source_norm=[1, 3],
        ratios={k: 1 for k in range(8)}, identity=0, drift=0.2,
    )


def test_reverse_and_roll_are_compared_with_paired_crops():
    a, b = [contrasts(fake_read(1, reverse)) for reverse in (True, False)]
    assert a == b
    assert a["pixel", "direction"] == 3
    assert a["matched_source", "direction"] == 0
    assert a["matched_placement", "direction"] == 2
    assert a["net_placement", "direction"] == 1.5
    group = dict(sample="a", group="p", observations=[
        fake_read(k, s, 1 + int(s)) for k in (1, 2) for s in (True, False)
    ])
    output = list(summarize([group], "test", "ovis"))
    assert len(output) == 336
    assert all(x["groups"] == x["n"] == 1 and x["low"] == x["high"] == x["mean"] for x in output)
    assert {x["mean"] for x in output if x["query"] == "direction" and
            x["contrast"] == "matched_placement"} == {2, 3, 4}
    with pytest.raises(ValueError):
        list(summarize([group, group], "test", "ovis"))
    group["observations"].pop()
    with pytest.raises(ValueError):
        list(summarize([group], "test", "ovis"))


def test_resampling_matches_original_group_ratio_estimator():
    groups = ["b", "a", "a", "d", "a", "b"]
    data = np.array([[1, 6], [3, 2], [-7, 4], [3, 1], [1, 1], [0, 1]])
    lo, hi = resample(groups, data)
    for j in range(2):
        a, b = paired_ci([(g, 0, 1) for g in groups],
                         [(g, x, 1) for g, x in zip(groups, data[:, j])])
        np.testing.assert_allclose([lo[j], hi[j]], [a, b])


def test_native_token_offsets_and_end_set():
    h = torch.arange(2 * 9 * 5, dtype=torch.float).reshape(2, 9, 5).remainder(7)
    h[1] = h[0]
    ctx = SimpleNamespace(
        lm=lambda *args, **kwargs: SimpleNamespace(last_hidden_state=h),
        head=lambda x: x, eos={0, 4}, extend=lambda *args: {},
    )
    items = dict(a=torch.ones(5, 3), b=torch.ones(5, 3))
    out, err = score(ctx, items, torch.zeros(3, 1, 5), [1, 3, 2, 1])
    assert out["a"] == out["b"] and err == 0
    for label, j, target in (("start", 4, {1}), ("mid", 6, {2}), ("end", 8, {0, 4})):
        assert out["a"][label] == float(stop_odds(h[0, j], target))

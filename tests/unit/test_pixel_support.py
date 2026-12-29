import math

import numpy as np
import pytest
import torch

from ocr_mech.metrics.pixel_support import READS, measures, record, summarize
from ocr_mech.tracing.pixel_support import calibrate, split_views, support


class Stripes:
    patch_size = 2
    merge_size = 2

    def __init__(self, grouped):
        self.grouped = grouped

    def __call__(self, images, do_resize, return_tensors):
        assert not do_resize and return_tensors == "pt"
        batch = []
        for im in images:
            a = torch.tensor(np.asarray(im))
            h, w = a.shape[0] // 2, a.shape[1] // 2
            v = a.reshape(h, 2, w, 2, 3).permute(0, 2, 4, 1, 3)
            if self.grouped:
                v = v.reshape(h // 2, 2, w // 2, 2, -1).transpose(1, 2)
            batch.append(v.reshape(h * w, -1))
        return {"image_grid_thw": torch.tensor([[1, h, w]] * len(images)), "pixel_values": torch.cat(batch)}


@pytest.mark.parametrize("grouped", [False, True])
def test_calibration_handles_plain_and_locally_grouped_patches(grouped):
    mapping, size = calibrate(Stripes(grouped), 3, 5)
    assert size == 12
    grid = torch.arange(15).view(3, 5).add(4)
    expected = torch.arange(15).repeat_interleave(4) if grouped else (
        torch.arange(15).view(3, 5).repeat_interleave(2, 0).repeat_interleave(2, 1).flatten()
    )
    assert torch.equal(mapping, expected)
    a = torch.zeros(60, size)
    b = a.clone()
    b[0, 0] = 1.0
    b[9, -1] = 0.01
    b[-1, 0] = -0.1
    local, other = support(a, b, mapping, grid)
    assert local.tolist() == [4, 6 if grouped else 8, 18]
    assert len(other) == 12 and not set(local.tolist()) & set(other.tolist())
    with pytest.raises(ValueError):
        support(a, b[:-1], mapping, grid)


def test_partition_reconstructs_donor_preserves_prompt_and_matches_budget():
    a = torch.zeros(5, 3)
    b = a.clone()
    b[1, 0] = 4
    b[2, 1] = 3
    rows, info = split_views(a, b, torch.tensor([1, 3]), torch.tensor([2]), controls=True)
    assert torch.equal(rows["local"] + rows["context"], b)
    assert torch.equal(rows["local"][2], a[2])
    assert info["changed"] == 2 and info["sites"] == 3
    assert info["ratios"] == pytest.approx([1] * 4)
    assert rows["forward"][1, 1] == 4 and rows["backward"][1, 2] == 4
    assert all(float(rows[k].norm()) == 3 for k in ("equal_local", "equal_context"))
    assert all(torch.equal(view[[0, 4]], a[[0, 4]]) for view in rows.values())
    with pytest.raises(ValueError, match="disjoint"):
        split_views(a, b, torch.tensor([1, 2]), torch.tensor([2]), controls=True)
    b[-1, 1] = 1
    with pytest.raises(ValueError, match="Non-image"):
        split_views(a, b, torch.tensor([1]), torch.tensor([2]), controls=True)


def test_zero_budget_keeps_reference_in_both_scaled_conditions():
    a = torch.zeros(5, 3)
    b = a.clone()
    b[1, 1] = 0.5
    rows, meta = split_views(a, b, torch.tensor([1]), torch.tensor([2]), controls=True)
    assert meta["zero"]
    assert torch.equal(rows["equal_local"], a) and torch.equal(rows["equal_context"], a)
    assert torch.equal(rows["local"], b)


def example():
    return {
        k: dict(
            own=int(k in ("original", "duplicate", "context")), alien=int(k in ("local", "swapped")),
            target=1, truncated=0, edits=0,
        )
        for k in READS
    }


def test_identity_contributions_cancel_and_do_not_require_new_donor():
    items = example()
    movement, effects = measures(items)
    assert movement["swapped"] == 1
    assert effects["local_contribution"] == 1 and effects["context_contribution"] == 0
    items["local"]["alien"] = 0
    movement, effects = measures(items)
    assert movement["local"] == 0.5
    assert effects["new_local_minus_context"] == 0
    assert effects["local_contribution"] + effects["context_contribution"] == movement["swapped"]
    del items["context"]
    with pytest.raises(ValueError):
        measures(items)


def test_two_directions_are_resampled_as_a_single_pair():
    reads = {k: {"ids": []} for k in READS}
    metadata = dict(sites=10, changed=2, local_norm=2, context_norm=1, zero=False, ratios=[1] * 4)
    saved = dict(reads=reads, erase=metadata, swap=metadata, identity=0, grid=[2, 5])
    first = record(saved, example(), reads)
    second = example()
    second["local"], second["context"] = second["context"], second["local"]
    reverse = record(saved, second, reads)
    rows = list(summarize([[first, reverse]]))
    r, = [r for r in rows if r["metric"] == "local_minus_context"]
    assert r["pairs"] == 1 and r["n"] == 2
    assert r["low"] == r["high"] == r["mean"] == 0
    assert math.isclose(r["fraction"], 0.2)
    with pytest.raises(ValueError):
        list(summarize([[first]]))

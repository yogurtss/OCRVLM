from PIL import Image
import numpy as np
import pytest
import torch

from ocr_mech.metrics.paired_identifiers import evaluate_pair, summarize
from ocr_mech.tracing.paired_identifiers import geometry, halves, matched_controls


def test_equal_height_crops_and_proportional_centers():
    raw = np.arange(15, dtype=np.uint8).reshape(5, 3)
    im = Image.fromarray(raw).convert("RGB")
    masks, crops = halves(im)
    assert np.array_equal(np.asarray(crops[0])[:, :, 0], raw[:3])
    assert np.array_equal(np.asarray(crops[1])[:, :, 1], raw[2:])
    assert np.all(np.asarray(masks[0])[3:] == 255)
    assert np.all(np.asarray(masks[1])[:2] == 255)
    assert geometry(200) == ((50, 150), 126, 52)
    with pytest.raises(ValueError):
        geometry(5)


def test_match_margin_perturbation_strength_per_token_not_between_regions():
    gen = torch.Generator().manual_seed(45)
    emb = torch.randn(3, 9, 13, generator=gen)
    grid = torch.arange(1, 9).reshape(2, 4)
    controls, ratios = matched_controls(emb, grid, 1)
    assert ratios == pytest.approx([1, 1])
    assert torch.equal(controls[:, 0], emb[0, 0].expand(2, -1))
    assert torch.equal(controls[:, grid[:, 1:]], emb[0, grid[:, 1:]].expand(2, -1, -1, -1))
    delta = (emb[1] - emb[0])[grid[:, 0]]
    assert not torch.equal(controls[0], controls[1])
    for control in controls:
        gap = (control - emb[0])[grid[:, 0]]
        assert torch.allclose(torch.linalg.norm(gap, dim=1), torch.linalg.norm(delta, dim=1))
    with pytest.raises(ValueError):
        matched_controls(emb[:1].expand(3, -1, -1), grid, 1)


def _record():
    a, b = targets = ["甲乙丙丁子丑", "abcdef"]
    t, u = labels = ["[6]", "[9]"]

    def result(text):
        return dict(pred=text, truncated=False)

    home = [result(a + u + b), result(b)]
    swapped = [result(b), result(a + t + b)]
    items = dict(
        id="x",
        forced=dict(
            home=home,
            swapped=swapped,
            unmarked=[result(a)] * 2,
            margin_swap=swapped,
            body_swap=home,
            roll_forward=home,
            roll_backward=home,
        ),
        native=dict(
            home=result(t + a + u + b), swapped=result(u + a + t + b), unmarked=result(a + b)
        ),
        original=result(a + "\n" + b),
        masked=[result(a), result(a)],
        cropped=[result(a), result(b)],
        control_ratios=[1, 1],
        shifts={"margin": 3, "body": 2},
        columns=3,
        drift=0.0,
        duplicate=True,
    )
    return items, targets, labels


def test_switch_needs_both_and_raw_read_keeps_excess():
    record, targets, labels = _record()
    out = evaluate_pair(record, labels, targets)
    for m in ("scan", "prefix_cut", "cropped", "split"):
        assert out["balanced", m, "switch"] == 1
        assert out["page", m, "cer"] == 0
    assert out["balanced", "prefix", "switch"] == out["balanced", "masked", "switch"] == 0
    assert out["balanced", "prefix", "first_switch"] == 1
    assert out["page", "full", "cer"] == 0
    assert out["interaction", "margin", "first"] == 1
    assert out["interaction", "body", "first"] == 0
    assert out["balanced", "lines", "empty"] == 0.5
    row = dict(
        sample_id="x",
        gt="\n".join(targets),
        meta=dict(first=targets[0], second=targets[1]),
        group_id="1",
    )
    with pytest.raises(ValueError):
        list(summarize([record] * 2, [row] * 2, labels, "toy"))
    table = list(summarize([record], [row], labels, "toy"))
    assert all(x["n"] == 1 and x["duplicate_errors"] == 0 for x in table)

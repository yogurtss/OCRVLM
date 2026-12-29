from types import SimpleNamespace

import pytest
import torch

from ocr_mech.metrics.hybrid_state import allocate, collapsed, ORDERS, NESTED
from ocr_mech.tracing.hybrid_state import mixed_cache


def cache(x):
    return SimpleNamespace(
        layers=[
            SimpleNamespace(keys=torch.full((1, 1, 3, 2), x), values=torch.full((1, 1, 3, 2), x)),
            SimpleNamespace(
                conv_states={1: torch.tensor([x])}, recurrent_states={1: torch.tensor([2 * x])}
            ),
        ]
    )


def test_exchange_thirty_two_independent_states():
    clean, old = cache(8), cache(1)
    for i in range(32):
        out = mixed_cache(clean, old, torch.tensor([1, 2, 4]), i)
        assert out.layers[0].keys[0, 0, :, 0].tolist() == [8 if i & v else 1 for v in (1, 2, 4)]
        assert out.layers[1].conv_states[1].item() == (8 if i & 8 else 1)
        assert out.layers[1].recurrent_states[1].item() == (16 if i & 16 else 2)
        out.layers[1].conv_states[1].zero_()
        out.layers[1].recurrent_states[1].zero_()
    assert clean.layers[1].conv_states[1].item() == 8 and old.layers[1].conv_states[1].item() == 1
    assert (
        clean.layers[1].recurrent_states[1].item() == 16
        and old.layers[1].recurrent_states[1].item() == 2
    )
    with pytest.raises(ValueError):
        mixed_cache(clean, old, torch.tensor([1, 2, 4]), 32)


def test_respecting_parent_vs_flat_attribution():
    assert len(ORDERS) == 120 and len(NESTED) == 48
    # A pure image × convolution × recurrence interaction.
    vals = [float((i & 25) == 25) for i in range(32)]
    trial = allocate(vals)
    assert trial["image"] == pytest.approx(0.5)
    assert trial["recurrent"] == trial["convolution"] == pytest.approx(0.25)
    assert trial["history"] == trial["prompt"] == 0
    assert trial["flat_image"] == pytest.approx(1 / 3)
    assert trial["interaction"] == 0.5 and trial["merged"] == pytest.approx(0.5)
    assert collapsed(vals) == [float((k & 9) == 9) for k in range(16)]
    with pytest.raises(ValueError):
        allocate(vals[:-1])

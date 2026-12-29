from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from ocr_mech.data.edge_order import order_controls
from ocr_mech.data.edge_pairs import HEIGHT, WIDTH
from ocr_mech.metrics.stop_routes import decompose, order_effects
from ocr_mech.tracing.stop_routes import exchange, group_ids


def test_independent_block_permutations_and_flip_preserve_row_histograms():
    rgb = np.random.default_rng(13).integers(0, 256, (HEIGHT, WIDTH, 3), dtype=np.uint8)
    (reversed_order, flipped), seams = order_controls(Image.fromarray(rgb))
    rev, flip = map(np.array, [reversed_order, flipped])
    for arr in (rev, flip):
        np.testing.assert_array_equal(rgb[:96], arr[:96])
        np.testing.assert_array_equal(np.sort(rgb, axis=1), np.sort(arr, axis=1))
    assert len(seams) == 3
    np.testing.assert_array_equal(rev[96:], flip[96:, ::-1])
    np.testing.assert_array_equal(rev[96:, -seams[0] :], rgb[96:, : seams[0]])
    with pytest.raises(ValueError):
        order_controls(Image.new("RGB", (1, 1)))


def cache(n, offset):
    x = torch.arange(n).reshape(1, 1, n, 1) + offset
    return SimpleNamespace(layers=[SimpleNamespace(keys=x, values=x + 3)])


def test_cache_coalitions_replace_both_k_and_v_and_exclude_the_query():
    group = group_ids(torch.tensor([[1, 2], [3, 4]]), 6, 3)
    assert group.tolist() == [2, 1, 1, 1, 1, 2, 4, 4]
    clean, perturbed = cache(8, 100), cache(8, 0)
    for mask in range(8):
        merged = exchange(clean, perturbed, group, mask)
        layer = merged.layers[0]
        expected = torch.arange(8) + ((group & mask) != 0) * 100
        assert torch.equal(layer.keys.flatten(), expected)
        assert torch.equal(layer.values.flatten(), expected + 3)
        layer.keys.zero_()
        layer.values.zero_()
    assert perturbed.layers[0].keys.sum() == 28
    assert clean.layers[0].values.sum() == 852
    with pytest.raises(ValueError):
        exchange(clean, cache(7, 0), group, 0)
    with pytest.raises(ValueError):
        group_ids(torch.tensor([[5, 6]]), 6, 1)


def test_allocation_splits_interactions_and_reports_different_conditional_effects():
    x = [3 * (m & 1) + 7 * (m >> 1 & 1) + 4 * ((m & 5) == 5) for m in range(8)]
    y = decompose(x)
    assert y["image"] == pytest.approx(5)
    assert y["prompt"] == pytest.approx(7)
    assert y["history"] == pytest.approx(2)
    assert y["image_first"] == 3
    assert y["image_last"] == 7
    assert y["image_minus_history"] == pytest.approx(3)
    assert y["total"] == 14
    with pytest.raises(ValueError):
        decompose(x[:-1])


def test_four_order_cells_recover_marginal_effects():
    names = ("three_quarters", "reversed", "flipped", "mirror")
    design = {k: dict(log_odds=[v]) for k, v in zip(names, [-5, -4, 1, 2], strict=True)}
    assert order_effects(design) == dict(flip=6, reverse=1, flip_minus_reverse=5, interaction=0)


def test_hybrid_cache_uses_an_independent_copy_of_all_recurrent_state():
    a, b = cache(4, 10), cache(4, 0)
    for original, v in ((a, 3.0), (b, 4.0)):
        original.layers.insert(
            0,
            SimpleNamespace(
                conv_states={0: torch.tensor(v)}, recurrent_states={0: torch.tensor(-v)}
            ),
        )
    groups = torch.tensor([1, 1, 2, 4])
    for mask, value in [(1, 4.0), (9, 3.0)]:
        changed = exchange(a, b, groups, mask)
        assert changed.layers[-1].keys.flatten().tolist() == [10, 11, 2, 3]
        layer = changed.layers[0]
        assert layer.conv_states[0].item() == value
        assert layer.recurrent_states[0].item() == -value
        layer.conv_states[0].zero_()
    assert a.layers[0].conv_states[0].item() == 3.0
    assert b.layers[0].conv_states[0].item() == 4.0
    attribution = decompose([2 * int((m & 9) == 9) + int(bool(m & 8)) for m in range(16)])
    assert attribution["memory"] == pytest.approx(2)
    assert attribution["image"] == pytest.approx(1)
    assert attribution["history"] == pytest.approx(0)

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from ocr_mech.tracing import line_cursor as cursor


def test_column_mass_counts_text_and_masks_future():
    q = torch.ones(1, 4, 6, 2)
    k = torch.ones(1, 2, 6, 2)
    grid = torch.tensor([[0, 1], [2, 3]])
    cols = cursor.column_mass(q, k, 1.0, grid, torch.tensor([4, 5]))
    assert cols.shape == (4, 2, 2)
    assert torch.allclose(cols[0], torch.tensor([[0.4, 0.4], [1 / 3, 1 / 3]]))
    k[:, :, 5, :] = 100
    perturbed = cursor.column_mass(q, k, 1.0, grid, torch.tensor([4, 5]))
    assert torch.equal(perturbed[:, 0], cols[:, 0])
    assert perturbed[:, 1].sum() < 1e-7


def test_cursor_uses_other_positions_and_rejects_too_few_queries():
    spans = [(i, i, i + 1) for i in range(7)]
    mass = torch.zeros(5, 7, 7)
    for i in range(7):
        mass[1:4, i, i] = 1.0
    mass[:, 2:5] = 0
    mass[0, 2:5] = 1
    keep, scores = cursor.locate_heads(mass, spans, 7, 3, 4)
    assert keep == [1, 2, 3] and scores == [1, 1, 1]
    assert cursor.locate_heads(mass, spans, 7, 1, 5) == ([], [])


def test_only_read_heads_present_on_active_model_and_cleanup():
    attn = nn.Linear(2, 2)
    layers = [nn.Identity(), SimpleNamespace(self_attn=attn)]
    with pytest.raises(RuntimeError):
        with cursor.attentions(layers) as records:
            assert list(records) == [1]
            assert len(attn._forward_pre_hooks) == 1
            raise RuntimeError
    assert not attn._forward_pre_hooks
    with pytest.raises(ValueError):
        with cursor.attentions(layers, {0, 1}):
            pass
    assert not attn._forward_pre_hooks


def test_alignment_skips_incomplete_bytes():
    tok = SimpleNamespace(decode=lambda ids, **kw: ("", "甲", "甲�", "甲乙", "甲乙丙")[len(ids)])
    zipped = cursor.aligned_queries(tok, [1, 2, 3, 4], "甲乙丙")
    assert zipped == [(0, 0, 1), (3, 2, 3)]
    with pytest.raises(ValueError):
        cursor.aligned_queries(tok, [1], "误")


def test_grid_requires_native_order():
    processor = SimpleNamespace(merge_size=2)
    ctx = SimpleNamespace(
        proc=SimpleNamespace(image_processor=processor),
        model=SimpleNamespace(config=SimpleNamespace(image_token_id=7)),
    )
    batch = dict(input_ids=torch.tensor([[3, 7, 7, 4]]), image_grid_thw=torch.tensor([[1, 2, 4]]))
    pos = torch.zeros(3, 1, 4, dtype=torch.long)
    pos[-1, 0, 2] = 1
    assert cursor.visual_grid(ctx, batch, pos).tolist() == [[1, 2]]
    with pytest.raises(ValueError):
        cursor.visual_grid(ctx, batch, pos.flip(-1))

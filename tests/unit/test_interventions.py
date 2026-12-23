import pytest
import torch

from ocr_mech.interventions.patch import heads, fixed_value
from ocr_mech.tracing.sites import HeadSpec
from ocr_mech.metrics.causal import contrasts, flip
from ocr_mech.experiments.exp1_probe import probe


def test_head_pre_projection():
    spec = HeadSpec(4, 2, 3)
    x = torch.arange(12).reshape(1, -1)
    y = heads(spec, [1], -x)(x)
    assert torch.equal(y, torch.cat((x[:, :3], -x[:, 3:6], x[:, 6:]), dim=1))
    assert [spec.kv(h) for h in range(4)] == [0, 0, 1, 1]
    with pytest.raises(ValueError):
        heads(spec, [1], x[:, :1])(x)


@pytest.mark.parametrize("head", range(4))
def test_fixed_a_against_recomputation(head):
    torch.manual_seed(11)
    spec = HeadSpec(4, 2, 3)
    r, d = torch.randn(2, 5, 2, 3)
    weights = torch.randn(4, 5).softmax(-1)
    copy = weights.clone()

    def full(v):
        return torch.einsum("hs,shd->hd", weights, v.repeat_interleave(2, dim=1))

    idx = [1, 4]
    patch = fixed_value(spec, head, weights, idx, d[idx].flatten(1), r[idx].flatten(1))
    current = full(r)
    result = patch(current.reshape(1, -1)).reshape(4, 3)
    changed = r.clone()
    changed[idx] = d[idx]
    expected = current.clone()
    expected[head] = full(changed)[head]
    torch.testing.assert_close(result, expected)
    assert torch.equal(weights, copy)


def test_factors_flip_and_probe():
    assert contrasts(dict(AA=4, AB=2, BA=-2, BB=-4)) == dict(beta_V=6, beta_P=2, gamma=0)
    assert flip([3, -2, 3, -1, -1], 2) == 3
    assert flip([-1, -2, 1, -1], 2) is None
    splits = ["discovery"] * 8 + ["selection"] * 4 + ["heldout"] * 4
    result = probe([[-1], [1]] * 8, [0, 1] * 8, splits, [0.1, 1], 12)
    assert result[0]["heldout"] == 1

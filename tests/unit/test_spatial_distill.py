"""Unit tests for Horizontal Neighbor Self-Distillation (HNSD) unified training counterpart."""

import torch

from ocr_mech.interventions.spatial_contrast import bounded_spatial_contrast_step
from ocr_mech.interventions.spatial_distill import (
    hnsd_loss,
    spatial_target_log_probs,
    swap_horizontal_visual_patches,
)


def test_hnsd_target_argmax_matches_hncd_step_exactly():
    """Verify training target pi* argmax is mathematically identical to training-free HNCD (v1 and v2)."""
    torch.manual_seed(0)
    mc_mask = torch.tensor([False, True, True, False, True, True])
    for _ in range(25):
        lg_s = torch.randn(6) * 2.0
        lg_d = torch.randn(6) * 2.0
        hncd_tok, _ = bounded_spatial_contrast_step(lg_s, lg_d, alpha=2.0, eps=1e-3, multichar_mask=mc_mask)
        target_lp = spatial_target_log_probs(
            lg_s.unsqueeze(0), lg_d.unsqueeze(0), alpha=2.0, eps=1e-3, multichar_mask=mc_mask
        )
        assert int(target_lp[0].argmax().item()) == hncd_tok

        # Also verify exact v2 unification (top_k + min_prob + max_top1_gain + tiny eps)
        hncd_v2_tok, _ = bounded_spatial_contrast_step(
            lg_s,
            lg_d,
            alpha=2.0,
            eps=2e-5,
            multichar_mask=mc_mask,
            top_k=4,
            min_prob=1e-3,
            max_top1_gain=0.08,
            max_gain_clip=6.0,
        )
        target_v2_lp = spatial_target_log_probs(
            lg_s.unsqueeze(0),
            lg_d.unsqueeze(0),
            alpha=2.0,
            eps=2e-5,
            multichar_mask=mc_mask,
            top_k=4,
            min_prob=1e-3,
            max_top1_gain=0.08,
            max_gain_clip=6.0,
        )
        assert int(target_v2_lp[0].argmax().item()) == hncd_v2_tok
        assert torch.allclose(target_v2_lp.exp().sum(dim=-1), torch.ones(1), atol=1e-5)


def test_hnsd_degraded_flag_anchors_to_reference():
    """On degraded images, pi* must fall back identically to pi_ref (preserving context disambiguation)."""
    lg_s = torch.tensor([[[3.0, 2.0, 0.0, -1.0]]])
    lg_d = torch.tensor([[[8.0, -4.0, 0.0, -1.0]]])
    mc_mask = torch.tensor([True, True, True, True])

    lp_clean = spatial_target_log_probs(
        lg_s, lg_d, alpha=2.0, eps=1e-3, multichar_mask=mc_mask, is_degraded=torch.tensor([False])
    )
    lp_deg = spatial_target_log_probs(
        lg_s, lg_d, alpha=2.0, eps=1e-3, multichar_mask=mc_mask, is_degraded=torch.tensor([True])
    )
    lp_ref = torch.log_softmax(lg_s, dim=-1)

    assert int(lp_clean[0, 0].argmax().item()) == 1
    assert torch.allclose(lp_deg, lp_ref, atol=1e-6)


def test_hnsd_loss_zero_kl_at_optimal_policy_and_optimizes_cleanly():
    """KL term vanishes at student == pi*, and gradient descent strictly lowers loss (including sparse v2 pi*)."""
    lg_s = torch.tensor([[[2.5, 1.8, -0.5, -1.0], [0.2, 3.0, -1.0, 0.0]]])
    lg_d = torch.tensor([[[6.0, -3.0, -0.5, -1.0], [0.1, 3.1, -1.0, 0.0]]])
    labels = torch.tensor([[-100, 1]])
    mc_mask = torch.tensor([True, True, True, True])

    target_lp = spatial_target_log_probs(lg_s, lg_d, alpha=2.0, eps=2e-5, multichar_mask=mc_mask, top_k=2)
    _, metrics = hnsd_loss(target_lp, lg_s, lg_d, labels, alpha=2.0, eps=2e-5, ce_weight=0.0, multichar_mask=mc_mask, top_k=2)
    assert metrics["kl_loss"] < 1e-6

    student = lg_s.clone().requires_grad_(True)
    opt = torch.optim.SGD([student], lr=0.5)
    loss0, _ = hnsd_loss(student, lg_s, lg_d, torch.tensor([[1, 1]]), alpha=2.0, ce_weight=0.2, multichar_mask=mc_mask)
    for _ in range(15):
        opt.zero_grad()
        loss, _ = hnsd_loss(student, lg_s, lg_d, torch.tensor([[1, 1]]), alpha=2.0, ce_weight=0.2, multichar_mask=mc_mask)
        loss.backward()
        opt.step()
    assert loss.item() < loss0.item()


def test_swap_horizontal_visual_patches_preserves_rows_and_perturbs_columns():
    # 3 rows x 8 cols, each row has distinct base 100*r + c so row leakage is immediately detectable
    grid = torch.tensor([[[100.0 * r + c] for c in range(8)] for r in range(3)]).reshape(24, 1)
    gen = torch.Generator().manual_seed(42)
    swapped = swap_horizontal_visual_patches(grid, gh=3, gw=8, n_swaps=3, generator=gen)
    assert swapped.shape == grid.shape
    assert not torch.allclose(swapped, grid)
    # Every row must stay strictly a permutation of its own original tokens (zero vertical row bleed!)
    orig_rows = grid.view(3, 8)
    swap_rows = swapped.view(3, 8)
    for r in range(3):
        assert sorted(orig_rows[r].tolist()) == sorted(swap_rows[r].tolist())

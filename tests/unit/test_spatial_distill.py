"""Unit tests for Horizontal Neighbor Self-Distillation (HNSD) unified training counterpart."""

import torch

from ocr_mech.interventions.spatial_contrast import bounded_spatial_contrast_step
from ocr_mech.interventions.spatial_distill import hnsd_loss, spatial_target_log_probs


def test_hnsd_target_argmax_matches_hncd_step_exactly():
    """Verify training target pi* argmax is mathematically identical to training-free HNCD."""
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

    assert int(lp_clean[0, 0].argmax().item()) == 1  # flipped by spatial contrast on sharp image
    assert torch.allclose(lp_deg, lp_ref, atol=1e-6)  # exact anchor to pi_ref on blurred image


def test_hnsd_loss_zero_kl_at_optimal_policy_and_optimizes_cleanly():
    """KL term vanishes at student == pi*, and gradient descent strictly lowers loss."""
    lg_s = torch.tensor([[[2.5, 1.8, -0.5, -1.0], [0.2, 3.0, -1.0, 0.0]]])
    lg_d = torch.tensor([[[6.0, -3.0, -0.5, -1.0], [0.1, 3.1, -1.0, 0.0]]])
    labels = torch.tensor([[-100, 1]])  # position 0 masked (prompt), position 1 active
    mc_mask = torch.tensor([True, True, True, True])

    target_lp = spatial_target_log_probs(lg_s, lg_d, alpha=2.0, eps=1e-3, multichar_mask=mc_mask)
    _, metrics = hnsd_loss(target_lp, lg_s, lg_d, labels, alpha=2.0, ce_weight=0.0, multichar_mask=mc_mask)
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

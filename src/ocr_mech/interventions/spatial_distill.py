"""Unified Training Counterpart: Horizontal Neighbor Self-Distillation (HNSD).

Mathematically unifies Training-Free HNCD and Training-Time HNSD under a single
KL-regularized spatial-specificity objective:

    max_pi  E_{y ~ pi}[ r_spatial(y | V, y_<t) ] - (1/alpha) * KL(pi || pi_ref)

where
    r_spatial(y | V, y_<t) = log((pi_ref(y | V, y_<t) + eps) / (pi_ref(y | S_h(V), y_<t) + eps))
    S_h(V)_{r, c} = 0.5 * (V_{r, c-1} + V_{r, c+1}).

The unique closed-form Gibbs optimal policy is:
    pi*(y | V, y_<t) proportional to pi_ref(y | V, y_<t) * exp(alpha * r_spatial(y | V, y_<t))

- Training-Free (HNCD): Online argmax of log pi* in Batch=2 (zero training, ~1.12x latency).
- Training (HNSD): Amortize pi* into single-pass student weights pi_theta (1.00x latency):
  * On sharp inputs (is_degraded=False) at multi-char lexical positions, distill pi* -> pi_theta.
  * On degraded/blurry inputs (is_degraded=True), anchor pi_theta -> pi_ref so the model learns
    end-to-end when to trust center-column strokes vs. language-prior disambiguation.
  * Because pi_theta only receives real inputs V (never S_h(V) as a gradient target), the student
    cannot exploit a smoothing-artifact detector shortcut.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def spatial_log_gain(
    logits_sharp: torch.Tensor,
    logits_neighbor: torch.Tensor,
    eps: float = 1e-3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(log_p_sharp, r_spatial)`` for arbitrary leading batch/sequence dimensions.

    Args:
        logits_sharp: Reference logits on original visual grid ``V``, shape ``(..., vocab)``.
        logits_neighbor: Reference logits on hollow-neighbor grid ``S_h(V)``, shape ``(..., vocab)``.
        eps: Probability floor preventing tail blowup.
    """
    lp_s = F.log_softmax(logits_sharp.float(), dim=-1)
    p_s = lp_s.exp()
    p_d = F.softmax(logits_neighbor.float(), dim=-1)
    gain = torch.log(p_s + eps) - torch.log(p_d + eps)
    return lp_s, gain


def spatial_target_log_probs(
    ref_logits_sharp: torch.Tensor,
    ref_logits_neighbor: torch.Tensor,
    alpha: float = 2.0,
    eps: float = 1e-3,
    multichar_mask: torch.Tensor | None = None,
    is_degraded: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute exact closed-form ``log pi*(. | V, y_<t)`` under the frozen reference model.

    Positions where greedy reference top-1 is not in ``multichar_mask`` or where ``is_degraded``
    is True fall back cleanly to ``log pi_ref(. | V, y_<t)`` (preserving single-char/markup
    syntax and degraded-image context disambiguation).
    """
    with torch.no_grad():
        lp_ref, gain = spatial_log_gain(ref_logits_sharp, ref_logits_neighbor, eps=eps)
        if alpha == 0.0:
            return lp_ref

        log_pi_star = F.log_softmax(lp_ref + alpha * gain, dim=-1)

        apply_mask = torch.ones(lp_ref.shape[:-1], dtype=torch.bool, device=lp_ref.device)
        if multichar_mask is not None:
            top1 = lp_ref.argmax(dim=-1)
            mc = multichar_mask.to(lp_ref.device)
            apply_mask = apply_mask & mc[top1]
        if is_degraded is not None:
            deg = is_degraded.to(lp_ref.device, dtype=torch.bool)
            while deg.ndim < apply_mask.ndim:
                deg = deg.unsqueeze(-1)
            apply_mask = apply_mask & (~deg)

        return torch.where(apply_mask.unsqueeze(-1), log_pi_star, lp_ref)


def hnsd_loss(
    student_logits: torch.Tensor,
    ref_logits_sharp: torch.Tensor,
    ref_logits_neighbor: torch.Tensor,
    labels: torch.Tensor,
    alpha: float = 2.0,
    eps: float = 1e-3,
    ce_weight: float = 0.25,
    multichar_mask: torch.Tensor | None = None,
    is_degraded: torch.Tensor | None = None,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute unified HNSD amortization KL + ground-truth CE loss on active response tokens.

    Args:
        student_logits: Trainable student logits on real visual input ``V``, shape ``(B, T, V)``.
        ref_logits_sharp: Frozen reference logits on ``V``, shape ``(B, T, V)``.
        ref_logits_neighbor: Frozen reference logits on ``S_h(V)``, shape ``(B, T, V)``.
        labels: Ground-truth token IDs (``ignore_index`` on prompt/padding tokens), shape ``(B, T)``.
        alpha: Spatial-specificity strength (identical parameter to test-time HNCD).
        eps: Probability floor (identical parameter to test-time HNCD).
        ce_weight: Weight of exact ground-truth cross-entropy anchor.
        multichar_mask: Optional boolean mask of multi-character lexical tokens.
        is_degraded: Optional per-example boolean tensor ``(B,)`` marking degraded/blurred images.

    Returns:
        ``(total_loss, metrics_dict)``.
    """
    valid = labels != ignore_index
    if not valid.any():
        zero = student_logits.sum() * 0.0
        return zero, {"kl_loss": 0.0, "ce_loss": 0.0, "total_loss": 0.0}

    target_lp = spatial_target_log_probs(
        ref_logits_sharp.detach(),
        ref_logits_neighbor.detach(),
        alpha=alpha,
        eps=eps,
        multichar_mask=multichar_mask,
        is_degraded=is_degraded,
    )
    student_lp = F.log_softmax(student_logits.float(), dim=-1)

    # Forward KL: KL(target || student) = sum_y target(y) * (log target(y) - log student(y))
    token_kl = (target_lp.exp() * (target_lp - student_lp)).sum(dim=-1)
    kl_loss = token_kl[valid].mean()

    ce_loss = F.cross_entropy(
        student_logits.float().reshape(-1, student_logits.shape[-1]),
        labels.reshape(-1),
        ignore_index=ignore_index,
    )
    total = kl_loss + ce_weight * ce_loss
    return total, {
        "kl_loss": float(kl_loss.detach().item()),
        "ce_loss": float(ce_loss.detach().item()),
        "total_loss": float(total.detach().item()),
    }

"""Training-time KL Self-Distillation (HNSD) for Spatial Contrastive Decoding.

Formulates contrastive decoding and KL knowledge distillation under the same regularized target distribution:

    pi*(y | V, y_<t) proportional to pi_ref(y | V, y_<t) * ((pi_ref(y | V, y_<t) + eps) / (pi_ref(y | S_h(V), y_<t) + eps))^alpha

Key properties:
- Exact argmax consistency between online ``bounded_spatial_contrast_step`` and ``spatial_target_log_probs``
  (including Top-K / min-probability plausibility filtering).
- Degradation-conditioned target: blurred/compressed views anchor ``pi*`` to ``pi_ref`` to retain
  language-context disambiguation under degraded visual input.
- Intra-row visual feature column swapping (``swap_horizontal_visual_patches``): randomly exchanges interior
  visual token columns within the same text row on clean images to construct visual-context mismatch states
  without requiring manual typo annotations or external teacher models.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def swap_horizontal_visual_patches(
    v_flat: torch.Tensor,
    gh: int,
    gw: int,
    n_swaps: int = 2,
    min_separation: int = 2,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Create a zero-label visual-context conflict view by swapping interior columns within rows.

    Preserves exact marginal token feature distribution and vertical row structure while creating
    localized stroke-vs-context mismatches along horizontal text lines.
    """
    if gh <= 0 or gw <= 0 or v_flat.shape[0] != gh * gw:
        raise ValueError(f"Expected v_flat of length {gh * gw}, got {v_flat.shape[0]}")
    if gw < 2 * min_separation + 1 or n_swaps <= 0:
        return v_flat.clone()

    dim = v_flat.shape[-1]
    out = v_flat.clone().view(gh, gw, dim)
    interior_lo = 1 if gw >= 5 else 0
    interior_hi = gw - 1 if gw >= 5 else gw
    span = interior_hi - interior_lo
    if span < min_separation + 1:
        return v_flat.clone()

    for _ in range(int(n_swaps)):
        r = int(torch.randint(0, gh, (1,), generator=generator, device=v_flat.device).item())
        c1 = int(torch.randint(interior_lo, interior_hi, (1,), generator=generator, device=v_flat.device).item())
        valid_c2 = [c for c in range(interior_lo, interior_hi) if abs(c - c1) >= min_separation]
        if not valid_c2:
            continue
        pick = int(torch.randint(0, len(valid_c2), (1,), generator=generator, device=v_flat.device).item())
        c2 = valid_c2[pick]
        tmp = out[r, c1].clone()
        out[r, c1] = out[r, c2]
        out[r, c2] = tmp

    return out.reshape(gh * gw, dim)


def spatial_log_gain(
    logits_sharp: torch.Tensor,
    logits_neighbor: torch.Tensor,
    eps: float = 1e-3,
    max_gain_clip: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(log_p_sharp, log_p_neighbor, r_spatial)`` for arbitrary leading dimensions."""
    lp_s = F.log_softmax(logits_sharp.float(), dim=-1)
    lp_d = F.log_softmax(logits_neighbor.float(), dim=-1)
    p_s = lp_s.exp()
    p_d = lp_d.exp()
    gain = torch.log(p_s + eps) - torch.log(p_d + eps)
    if max_gain_clip is not None and max_gain_clip > 0.0:
        gain = gain.clamp(min=-float(max_gain_clip), max=float(max_gain_clip))
    return lp_s, lp_d, gain


def spatial_target_log_probs(
    ref_logits_sharp: torch.Tensor,
    ref_logits_neighbor: torch.Tensor,
    alpha: float = 2.0,
    eps: float = 1e-3,
    multichar_mask: torch.Tensor | None = None,
    is_degraded: torch.Tensor | None = None,
    *,
    top_k: int = 0,
    min_prob: float = 0.0,
    max_top1_gain: float | None = None,
    max_gain_clip: float | None = None,
    ref_logits_vertical: torch.Tensor | None = None,
    struct_mask: torch.Tensor | None = None,
    struct_mode: str = "mean",
    alpha_struct: float = 0.0,
    eps_struct: float = 2e-2,
    min_prob_struct: float = 5e-3,
    rel_plausibility_struct: float = 0.10,
) -> torch.Tensor:
    """Compute exact closed-form ``log pi*(. | V, y_<t)`` under the frozen reference model.

    Unifies 1D horizontal lexical contrast (``S_h`` on multi-character lexical positions) with
    optional 2D orthogonal axial structural contrast (``max(g_h, g_v)`` on table-topology
    positions) inside a single closed-form KL teacher distribution.
    """
    with torch.no_grad():
        lp_ref, lp_nbr, gain = spatial_log_gain(
            ref_logits_sharp, ref_logits_neighbor, eps=eps, max_gain_clip=max_gain_clip
        )
        top1 = lp_ref.argmax(dim=-1)
        out_lp = lp_ref

        if alpha != 0.0:
            raw_score = lp_ref + alpha * gain
            if top_k > 0 or min_prob > 0.0:
                p_s = lp_ref.exp()
                valid = torch.ones_like(raw_score, dtype=torch.bool)
                if min_prob > 0.0:
                    valid = valid & (p_s >= float(min_prob))
                if top_k > 0 and top_k < raw_score.shape[-1]:
                    kth_vals = torch.topk(lp_ref, k=int(top_k), dim=-1).values[..., -1:]
                    valid = valid & (lp_ref >= kth_vals)
                valid.scatter_(-1, top1.unsqueeze(-1), True)
                raw_score = raw_score.masked_fill(~valid, float("-inf"))

            log_pi_lex = F.log_softmax(raw_score, dim=-1)

            apply_mask = torch.ones(lp_ref.shape[:-1], dtype=torch.bool, device=lp_ref.device)
            if multichar_mask is not None:
                mc = multichar_mask.to(lp_ref.device)
                apply_mask = apply_mask & mc[top1]
            if max_top1_gain is not None:
                top1_lp_s = lp_ref.gather(-1, top1.unsqueeze(-1)).squeeze(-1)
                top1_lp_d = lp_nbr.gather(-1, top1.unsqueeze(-1)).squeeze(-1)
                apply_mask = apply_mask & ((top1_lp_s - top1_lp_d) <= float(max_top1_gain))
            if is_degraded is not None:
                deg = is_degraded.to(lp_ref.device, dtype=torch.bool)
                while deg.ndim < apply_mask.ndim:
                    deg = deg.unsqueeze(-1)
                apply_mask = apply_mask & (~deg)

            out_lp = torch.where(apply_mask.unsqueeze(-1), log_pi_lex, out_lp)

        if alpha_struct > 0.0 and struct_mask is not None and ref_logits_vertical is not None:
            sm = struct_mask.to(lp_ref.device)
            _, _, g_h_st = spatial_log_gain(
                ref_logits_sharp, ref_logits_neighbor, eps=eps_struct, max_gain_clip=max_gain_clip
            )
            _, _, g_v_st = spatial_log_gain(
                ref_logits_sharp, ref_logits_vertical, eps=eps_struct, max_gain_clip=max_gain_clip
            )
            g_perp = 0.5 * (g_h_st + g_v_st) if struct_mode.lower() == "mean" else torch.maximum(g_h_st, g_v_st)
            st_score = lp_ref + float(alpha_struct) * g_perp
            p_s = lp_ref.exp()
            st_valid = sm.expand_as(st_score)
            if min_prob_struct > 0.0:
                st_valid = st_valid & (p_s >= float(min_prob_struct))
            if rel_plausibility_struct > 0.0:
                top1_p = p_s.gather(-1, top1.unsqueeze(-1))
                st_valid = st_valid & (p_s >= float(rel_plausibility_struct) * top1_p)
            st_valid = st_valid.clone()
            st_valid.scatter_(-1, top1.unsqueeze(-1), True)
            st_score = st_score.masked_fill(~st_valid, float("-inf"))
            log_pi_st = F.log_softmax(st_score, dim=-1)

            st_apply = sm[top1]
            if is_degraded is not None:
                deg = is_degraded.to(lp_ref.device, dtype=torch.bool)
                while deg.ndim < st_apply.ndim:
                    deg = deg.unsqueeze(-1)
                st_apply = st_apply & (~deg)
            out_lp = torch.where(st_apply.unsqueeze(-1), log_pi_st, out_lp)

        return out_lp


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
    *,
    top_k: int = 0,
    min_prob: float = 0.0,
    max_top1_gain: float | None = None,
    max_gain_clip: float | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute unified HNSD amortization KL + optional ground-truth CE loss on active tokens."""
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
        top_k=top_k,
        min_prob=min_prob,
        max_top1_gain=max_top1_gain,
        max_gain_clip=max_gain_clip,
    )
    student_lp = F.log_softmax(student_logits.float(), dim=-1)

    # Numerically safe forward KL: sum_{target > 0} target * (log target - log student)
    target_p = target_lp.exp()
    kl_terms = torch.where(target_p > 0.0, target_p * (target_lp - student_lp), torch.zeros_like(student_lp))
    token_kl = kl_terms.sum(dim=-1)
    kl_loss = token_kl[valid].mean()

    if ce_weight > 0.0:
        ce_loss = F.cross_entropy(
            student_logits.float().reshape(-1, student_logits.shape[-1]),
            labels.reshape(-1),
            ignore_index=ignore_index,
        )
        ce_val = float(ce_loss.detach().item())
        total = kl_loss + float(ce_weight) * ce_loss
    else:
        ce_val = 0.0
        total = kl_loss

    return total, {
        "kl_loss": float(kl_loss.detach().item()),
        "ce_loss": ce_val,
        "total_loss": float(total.detach().item()),
    }

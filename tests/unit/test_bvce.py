"""Unit tests for Bayesian Visual-Evidence Cross-Examination (BVCE)."""

from __future__ import annotations

import pytest
import torch

from ocr_mech.interventions.bvce import (
    BVCEConfig,
    compute_bvce_objective,
    compute_c3e_gain,
    oacd_lazy_trigger_threshold,
)


def test_bvce_config_defaults():
    cfg = BVCEConfig()
    assert cfg.pmi_lambda == 0.5
    assert cfg.verify_mode == "c3e"
    assert cfg.accept_margin == 0.5
    assert cfg.enable_dsha_proposal is True
    assert cfg.enable_oacd_proposal is True
    assert cfg.dsha_min_ite == 1.5
    assert cfg.mv_gate_tau == -1.5


def test_c3e_gain_decision_point_and_downstream_coherence():
    # Identical sequences -> exactly 0 gain
    fb = torch.tensor([-0.1, -0.2, -0.1, -0.1])
    bb = torch.tensor([-1.0, -0.1, -1.0, -1.0])
    tot, dec, down, t0 = compute_c3e_gain(fb, bb, [1, 2, 3, 4], fb, bb, [1, 2, 3, 4])
    assert tot == 0.0 and dec == 0.0 and down == 0.0 and t0 == 4

    # True prior-override fix at t*=1 with coherent downstream tokens (t=2,3)
    fp_ok = torch.tensor([-0.1, -0.4, -0.05, -0.05])
    bp_ok = torch.tensor([-1.0, -4.0, -1.0, -1.0])
    tot_ok, dec_ok, down_ok, t0_ok = compute_c3e_gain(
        fb, bb, [1, 2, 3, 4], fp_ok, bp_ok, [1, 9, 3, 4], pmi_lambda=0.5
    )
    assert t0_ok == 1
    assert dec_ok > 1.5  # strong decision-point visual PMI gain
    assert down_ok > 0.0  # downstream visual coherence improved!
    assert tot_ok > 0.5  # exceeds Bayes-factor margin

    # Real5 cascade at t*=1: small decision gain but downstream misalignment crashes visual log-prob
    fp_bad = torch.tensor([-0.1, -0.4, -2.5, -2.5])
    bp_bad = torch.tensor([-1.0, -3.0, -4.5, -4.5])
    tot_bad, _, down_bad, _ = compute_c3e_gain(
        fb, bb, [1, 2, 3, 4], fp_bad, bp_bad, [1, 9, 8, 7], pmi_lambda=0.5
    )
    assert down_bad < -4.0
    assert tot_bad < 0.0  # decisively rejected!


def test_bvce_objective_exact_bayesian_decomposition():
    lp_full = torch.tensor([-0.2, -0.5, -0.1, -0.4])
    lp_blind = torch.tensor([-3.0, -2.5, -0.5, -2.0])

    # lambda = 0.0 -> pure visual log-likelihood
    s0 = compute_bvce_objective(lp_full, lp_blind, pmi_lambda=0.0)
    assert s0.n_tokens == 4
    assert s0.objective == pytest.approx(s0.full_mean, abs=1e-6)

    # lambda = 1.0 -> pure Visual PMI
    s1 = compute_bvce_objective(lp_full, lp_blind, pmi_lambda=1.0)
    assert s1.objective == pytest.approx(s1.pmi_mean, abs=1e-6)
    assert s1.pmi_mean == pytest.approx(s1.full_mean - s1.blind_mean, abs=1e-6)

    # lambda = 0.5 -> exact midpoint: 0.5 * full_mean + 0.5 * pmi_mean
    s05 = compute_bvce_objective(lp_full, lp_blind, pmi_lambda=0.5)
    assert s05.objective == pytest.approx(0.5 * s05.full_mean + 0.5 * s05.pmi_mean, abs=1e-6)

    # Self-identity when visual == blind -> zero visual information gain
    s_id = compute_bvce_objective(lp_blind, lp_blind, pmi_lambda=0.5)
    assert s_id.pmi_mean == pytest.approx(0.0, abs=1e-6)

    # Empty sequence safety
    s_emp = compute_bvce_objective(torch.tensor([]), torch.tensor([]), pmi_lambda=0.5)
    assert s_emp.n_tokens == 0 and s_emp.objective == 0.0


def test_bvce_separates_prior_override_from_gibberish_cascade():
    # Scenario A: True prior-override fix (visually clear token y_true vs copied prior y_prior)
    # y_prior: high full (-0.1) AND very high blind (-0.15) -> low PMI (+0.05)
    # y_true : slightly lower full (-0.35) BUT very low blind (-4.0) -> high PMI (+3.65)
    prior_f = torch.tensor([-0.10, -0.05, -0.05])
    prior_b = torch.tensor([-0.15, -1.00, -1.00])
    true_f = torch.tensor([-0.35, -0.05, -0.05])
    true_b = torch.tensor([-4.00, -1.00, -1.00])

    # Pure likelihood (lambda=0) FAILS (picks prior!)
    assert (
        compute_bvce_objective(prior_f, prior_b, 0.0).objective
        > compute_bvce_objective(true_f, true_b, 0.0).objective
    )
    # BVCE midpoint (lambda=0.5) SUCCEEDS (picks true visible fix!)
    assert (
        compute_bvce_objective(true_f, true_b, 0.5).objective
        > compute_bvce_objective(prior_f, prior_b, 0.5).objective
    )

    # Scenario B: Real5 off-grid misalignment cascade (bad flip causes low visual likelihood downstream!)
    crash_f = torch.tensor([-0.40, -3.50, -3.80, -3.20])
    crash_b = torch.tensor([-4.00, -4.50, -4.50, -4.50])
    clean_f = torch.tensor([-0.10, -0.08, -0.08, -0.08])
    clean_b = torch.tensor([-0.50, -2.00, -2.00, -2.00])

    # Pure PMI (lambda=1.0) can be fooled or noisy, while BVCE (lambda=0.5) decisively rejects cascade!
    assert (
        compute_bvce_objective(clean_f, clean_b, 0.5).objective
        > compute_bvce_objective(crash_f, crash_b, 0.5).objective
    )


def test_oacd_lazy_trigger_threshold_soundness():
    # For rel_plausibility=0.10, min_prob=0.005: max p_top1 where runner-up >= 0.10 * p_top1 is 1/1.10 = 0.90909
    th = oacd_lazy_trigger_threshold(0.10, 0.005)
    assert 0.9090 < th < 0.9100
    # When rel_plausibility=0, bound reduces to 1 - min_prob
    th0 = oacd_lazy_trigger_threshold(0.0, 0.005)
    assert 0.9950 < th0 < 0.9960


def test_bvce_prompt_hook_cleanup():
    from ocr_mech.interventions.bvce import _capture_prompt_embeddings

    lm = torch.nn.Identity()
    emb, pos = torch.zeros(1, 2, 3), torch.arange(2)[None]
    batch = dict(inputs_embeds=emb, position_ids=pos)
    assert _capture_prompt_embeddings(lm, lm, batch) == (emb, pos)
    assert not lm._forward_pre_hooks
    with pytest.raises(KeyError, match="position_ids"):
        _capture_prompt_embeddings(lm, lm, dict(inputs_embeds=emb))
    assert not lm._forward_pre_hooks

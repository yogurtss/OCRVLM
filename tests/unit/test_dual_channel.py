"""Unit tests for Depth-Stratified Dual-Channel Debiasing (DS-DCD)."""

from __future__ import annotations

import torch
import pytest

from ocr_mech.interventions.dual_channel import (
    DualChannelConfig,
    build_dsha_attention_mask,
    dsha_select_token,
    is_cosmetic_latex_flip,
    is_latex_control_context,
    is_layout_anchor_token,
    resolve_layer_indices,
)


def test_latex_control_context_detection():
    assert is_latex_control_context("\\")
    assert is_latex_control_context("u^2 + \\")
    assert is_latex_control_context("\\begin{")
    assert is_latex_control_context("\\end{")
    assert is_latex_control_context("\\mathrm{")
    assert is_latex_control_context("\\operatorname*{")
    assert not is_latex_control_context("hello world")
    assert not is_latex_control_context("The benchmark ")
    assert not is_latex_control_context("\\frac{1}{2} + x")


def test_cosmetic_latex_flip_guard():
    assert is_cosmetic_latex_flip("\\", "{\\")
    assert is_cosmetic_latex_flip("\\text", " \\text")
    assert is_cosmetic_latex_flip("{", " ")
    assert is_cosmetic_latex_flip("\\binom", "{\\binom")
    assert not is_cosmetic_latex_flip("4", "2")
    assert not is_cosmetic_latex_flip("_", "4")
    assert not is_cosmetic_latex_flip("_{", "4")
    assert not is_cosmetic_latex_flip("x", "t")


def test_layout_anchor_token_detection_and_defaults():
    assert is_layout_anchor_token("\\\\")
    assert is_layout_anchor_token("\\quad")
    assert is_layout_anchor_token("\\end")
    assert is_layout_anchor_token(" &")
    assert is_layout_anchor_token("\n")
    assert is_layout_anchor_token("")
    assert not is_layout_anchor_token("4")
    assert not is_layout_anchor_token("_{")
    assert not is_layout_anchor_token("t")
    assert not is_layout_anchor_token("2")

    cfg = DualChannelConfig()
    assert cfg.dsha_require_span_repeat is True
    assert cfg.dsha_protect_layout_anchors is True
    assert cfg.dsha_min_ite == 1.5
    assert cfg.mv_gate_tau == -1.5


def test_resolve_layer_indices_runtime():
    cfg = DualChannelConfig()
    l_cut, vis = resolve_layer_indices(18, cfg)
    assert l_cut == 12
    assert vis == (12,)

    l_cut24, vis24 = resolve_layer_indices(24, cfg)
    assert l_cut24 == 16
    assert vis24 == (16,)

    cfg_custom = DualChannelConfig(dsha_cut_layer=10, mv_layers=(11,))
    assert resolve_layer_indices(18, cfg_custom) == (10, (11,))


def test_dsha_attention_mask_distant_and_control():
    # Prompt len = 10, decoded len = 3, window = 4 -> nothing to mask
    assert build_dsha_attention_mask(13, 10, 4, torch.device("cpu"), torch.float32) is None

    # Prompt len = 10, decoded len = 7 (seq_len=17), window = 4 -> mask [10, 11, 12]
    m = build_dsha_attention_mask(17, 10, 4, torch.device("cpu"), torch.float32, mask_mode="distant")
    assert m is not None and m.shape == (1, 1, 1, 17)
    flat = m.view(-1)
    assert (flat[:10] == 0.0).all()
    assert (flat[10:13] < -1e30).all()
    assert (flat[13:] == 0.0).all()

    # Recent falsification control: masks same count (3) of recent decoded tokens [13, 14, 15], keeps self [16]
    mc = build_dsha_attention_mask(17, 10, 4, torch.device("cpu"), torch.float32, mask_mode="recent_control")
    assert mc is not None
    fc = mc.view(-1)
    assert (fc[:13] == 0.0).all()
    assert (fc[13:16] < -1e30).all()
    assert fc[16] == 0.0


def test_dsha_select_token_identity_and_flip():
    # Self-identity: when dehist == sharp, top1 must never change!
    logits = torch.tensor([-2.0, 3.0, 1.5, -4.0])
    nxt, chg = dsha_select_token(logits, logits.clone(), beta=0.5, min_prob=0.005, min_ite=1.5)
    assert nxt == 1 and not chg

    # History override reversal: ITE = (2.5 - 0.2) - (0.5 - 2.0) = +3.8 >= 1.5 -> flips!
    lg_full = torch.tensor([-5.0, 2.0, 0.5, -6.0])
    lg_dehist = torch.tensor([-5.0, 0.2, 2.5, -6.0])
    nxt, chg = dsha_select_token(lg_full, lg_dehist, beta=0.5, min_prob=0.005, min_ite=1.5)
    assert nxt == 2 and chg

    # Causal ITE protection: tiny knife-edge shift (ITE = +0.4 < 1.5) must NOT flip!
    lg_knife_full = torch.tensor([-5.0, 0.2, 0.0, -6.0])
    lg_knife_dehist = torch.tensor([-5.0, 0.0, 0.2, -6.0])
    nxt_k, chg_k = dsha_select_token(lg_knife_full, lg_knife_dehist, beta=0.5, min_prob=0.005, min_ite=1.5)
    assert nxt_k == 1 and not chg_k

    # Plausibility protection: implausible token 3 (p_s < 0.005) cannot win even if dehist spikes
    lg_dehist_noisy = torch.tensor([-5.0, 1.0, 0.0, 8.0])
    nxt_p, chg_p = dsha_select_token(lg_full, lg_dehist_noisy, beta=0.5, min_prob=0.005, min_ite=1.5)
    assert nxt_p == 1 and not chg_p

    # Candidate mask restriction (e.g. OTSL structural closure)
    cand = torch.tensor([True, True, False, False])
    nxt_c, chg_c = dsha_select_token(lg_full, lg_dehist, beta=0.5, min_prob=0.005, min_ite=1.5, candidate_mask=cand)
    assert nxt_c == 1 and not chg_c

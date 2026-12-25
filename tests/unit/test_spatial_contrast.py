"""Unit tests for 1D Horizontal Neighbor-Contrastive Decoding (HNCD v1/v2) and decisive baselines."""

import torch

from ocr_mech.interventions.spatial_contrast import (
    bounded_spatial_contrast_step,
    bounded_structural_contrast_step,
    build_multichar_mask,
    build_reference_grid,
    build_subword_continuation_tables,
    build_table_struct_vocab,
    horizontal_hollow_neighbors,
    resolve_eos_ids,
    vertical_hollow_neighbors,
    visual_high_freq_ratio,
)
from ocr_mech.interventions.spatial_distill import spatial_target_log_probs


class _DummyTokenizer:
    all_special_ids = [0]
    eos_token_id = 0

    def __init__(self, tokens: list[str]):
        self._tokens = tokens

    def get_vocab(self) -> dict[str, int]:
        return {t: i for i, t in enumerate(self._tokens)}

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(self._tokens[i] for i in ids)


def test_build_multichar_mask_excludes_markup_and_single_chars():
    tok = _DummyTokenizer(["<eos>", "a", "中", " the", "中国", "\\frac", "<fcel>", "123", "x_1", "ab"])
    mask = build_multichar_mask(tok, vocab_size=len(tok._tokens))
    # Only " the", "中国", "ab" have >= 2 alphabetic/ideograph chars and no markup
    assert mask.tolist() == [False, False, False, True, True, False, False, False, False, True]


def test_horizontal_hollow_neighbors_exact_1d_average_and_dilation():
    # Grid height=2, width=4, dim=1: row 0 = [0, 10, 20, 30], row 1 = [1, 2, 3, 4]
    v = torch.tensor([[0.0], [10.0], [20.0], [30.0], [1.0], [2.0], [3.0], [4.0]])
    out = horizontal_hollow_neighbors(v, gh=2, gw=4).squeeze(-1).tolist()
    assert out == [5.0, 10.0, 20.0, 25.0, 1.5, 2.0, 3.0, 3.5]

    # Guard-band dilation=2 on 1x5 row [0, 10, 20, 30, 40]: center col 2 uses cols 0 and 4 -> 20
    v5 = torch.tensor([[0.0], [10.0], [20.0], [30.0], [40.0]])
    out_d2 = horizontal_hollow_neighbors(v5, gh=1, gw=5, dilation=2).squeeze(-1).tolist()
    assert out_d2 == [10.0, 15.0, 20.0, 25.0, 30.0]


def test_horizontal_and_vertical_hollow_orthogonal_anisotropy():
    # Constant rows stay invariant under horizontal kernel; constant columns stay invariant under vertical kernel
    v_rows = torch.cat([torch.full((5, 3), 100.0), torch.full((5, 3), -50.0)], dim=0)
    assert torch.allclose(horizontal_hollow_neighbors(v_rows, gh=2, gw=5), v_rows)

    col_pattern = torch.tensor([[10.0], [20.0], [30.0], [40.0]])  # 1x4
    v_cols = col_pattern.repeat(3, 1)  # 3 rows x 4 cols, constant along vertical axis
    assert torch.allclose(vertical_hollow_neighbors(v_cols, gh=3, gw=4), v_cols)

    for mode in ("horizontal", "horizontal_wide", "vertical", "2d_ring", "2d_gaussian", "mean_erased", "identical"):
        ref = build_reference_grid(v_cols, gh=3, gw=4, reference_mode=mode)
        assert ref.shape == v_cols.shape
    assert visual_high_freq_ratio(v_cols, build_reference_grid(v_cols, 3, 4, "identical")) == 0.0


def test_bounded_contrast_identity_at_alpha_zero():
    lg_s = torch.tensor([1.0, 5.0, 2.0, -1.0])
    lg_d = torch.tensor([10.0, 0.0, 0.0, 0.0])
    nxt, chg = bounded_spatial_contrast_step(lg_s, lg_d, alpha=0.0, eps=1e-3)
    assert nxt == 1 and chg is False


def test_bounded_contrast_respects_multichar_mask():
    lg_s = torch.tensor([3.0, 2.5, 0.0])
    lg_d = torch.tensor([10.0, -5.0, 0.0])
    mc_mask = torch.tensor([False, True, True])
    nxt, chg = bounded_spatial_contrast_step(lg_s, lg_d, alpha=3.0, eps=1e-3, multichar_mask=mc_mask)
    assert nxt == 0 and chg is False


def test_bounded_contrast_flips_prior_overwrite_without_tail_blowup():
    p_s = torch.tensor([0.80, 0.19, 0.001, 0.009])
    p_d = torch.tensor([0.99, 0.005, 1e-7, 0.0049999])
    lg_s = torch.log(p_s)
    lg_d = torch.log(p_d)
    mc_mask = torch.tensor([True, True, True, True])
    nxt, chg = bounded_spatial_contrast_step(lg_s, lg_d, alpha=3.0, eps=1e-3, multichar_mask=mc_mask)
    assert nxt == 1 and chg is True


def test_v2_plausibility_set_breaks_99pct_ceiling_while_blocking_tail_noise():
    # Token 0 (overconfident prior): p_s = 0.996 > 0.99075 ceiling, p_d = 0.996 (0 visual drop)
    # Token 1 (true visible subword): p_s = 0.003, p_d = 1e-6 (3000x visual drop!)
    # Token 2 (tail noise): p_s = 1e-5, p_d = 1e-9 (rejected by min_prob=5e-4)
    # Token 3 (filler): p_s = 0.00099, p_d = 0.003998999
    p_s = torch.tensor([0.996, 0.003, 1e-5, 0.00099])
    p_d = torch.tensor([0.996, 1e-6, 1e-9, 0.003998999])
    lg_s, lg_d = torch.log(p_s), torch.log(p_d)
    mc = torch.tensor([True, False, False, True])

    # v1 (fixed eps=1e-3) is mathematically locked above 99.075% -> stuck on prior token 0
    nxt_v1, chg_v1 = bounded_spatial_contrast_step(lg_s, lg_d, alpha=2.0, eps=1e-3, multichar_mask=mc)
    assert nxt_v1 == 0 and chg_v1 is False

    # v2 (top_k + min_prob + eps=2e-5) breaks the ceiling cleanly -> rescues token 1, ignores noise token 2
    nxt_v2, chg_v2 = bounded_spatial_contrast_step(
        lg_s, lg_d, alpha=2.0, eps=2e-5, multichar_mask=mc, top_k=8, min_prob=5e-4
    )
    assert nxt_v2 == 1 and chg_v2 is True


def test_v2_asymmetric_prior_override_gate_protects_visually_grounded_words():
    # Normal visually grounded long word (token 0, e.g. ' current'): drops 0.90 -> 0.72 under hollowing (gain=+0.223)
    # Shorter prefix subword (token 1, e.g. ' cur'): drops 0.09 -> 0.005 (gain=+2.89)
    p_s = torch.tensor([0.90, 0.09, 0.01])
    p_d = torch.tensor([0.72, 0.005, 0.275])
    lg_s, lg_d = torch.log(p_s), torch.log(p_d)
    mc = torch.tensor([True, True, False])

    # Without asymmetric gate, shorter prefix subword steals top-1
    nxt_ungated, _ = bounded_spatial_contrast_step(lg_s, lg_d, alpha=2.0, eps=1e-3, multichar_mask=mc)
    assert nxt_ungated == 1

    # With max_top1_gain=0.10, token 0's +0.223 visual drop proves genuine stroke support -> protected!
    nxt_gated, chg_gated = bounded_spatial_contrast_step(
        lg_s, lg_d, alpha=2.0, eps=1e-3, multichar_mask=mc, max_top1_gain=0.10
    )
    assert nxt_gated == 0 and chg_gated is False


def test_subword_continuation_and_length_penalty_and_eos_resolution():
    tok = _DummyTokenizer(["<eos>", " number", " nv", " mber", "mber", "<fcel>"])
    alpha_len, lead_space = build_subword_continuation_tables(tok, vocab_size=6)
    assert alpha_len.tolist() == [0, 6, 2, 4, 4, 0]
    assert lead_space.tolist() == [False, True, True, True, False, False]

    # At continuation step after ' nv', forbidding leading-space tokens picks 'mber' (4) over ' mber' (3)
    lg_s = torch.tensor([-5.0, -4.0, -4.0, 3.0, 2.2, -5.0])
    nxt, chg = bounded_spatial_contrast_step(lg_s, None, alpha=0.0, forbid_mask=lead_space)
    assert nxt == 4 and chg is True

    # Length-penalty baseline penalizes multichar token 1 (' number') vs single-char fallback
    mc = torch.tensor([False, True, False, True, True, False])
    lg_lp = torch.tensor([-5.0, 2.0, 1.2, -5.0, -5.0, -5.0])
    nxt_lp, chg_lp = bounded_spatial_contrast_step(lg_lp, None, alpha=0.0, multichar_mask=mc, length_penalty=1.0)
    assert nxt_lp == 2 and chg_lp is True

    # Non-expanding BPE + leading-space parity blocks longer super-chunk & space-mismatch flips
    tok2 = _DummyTokenizer(["<eos>", " 一点", " 一点点", "一", " 一", "\n"])
    alen2, lspace2 = build_subword_continuation_tables(tok2, vocab_size=6)
    p_s2 = torch.tensor([1e-6, 0.75, 0.08, 0.06, 0.08, 0.029999])
    p_d2 = torch.tensor([1e-6, 0.96, 0.001, 0.001, 0.002, 0.035999])
    nxt_bpe, chg_bpe = bounded_spatial_contrast_step(
        torch.log(p_s2),
        torch.log(p_d2),
        alpha=2.0,
        eps=1e-3,
        non_expanding_bpe=True,
        preserve_leading_space=True,
        alpha_len_table=alen2,
        leading_space_table=lspace2,
    )
    # Token 2 (' 一点点', len=3 > 2), Token 3 ('一', no space), Token 5 ('\n', non-lexical) all blocked -> picks Token 4 (' 一')
    assert nxt_bpe == 4 and chg_bpe is True

    class _Cfg:
        eos_token_id = [2, 100273]

    class _Model:
        config = _Cfg()
        generation_config = _Cfg()

    assert resolve_eos_ids(_Model(), tok, extra_eos=99) == {0, 2, 99, 100273}


def test_table_struct_vocab_and_orthogonal_max_contrast_and_distill_parity():
    tok = _DummyTokenizer([
        "<eos>", "<fcel>", "<ecel>", "<lcel>", "<ucel>", "<xcel>", "<nl>",
        ">", " colspan", " rowspan", "4", "5", "Tokens", "<td>",
    ])
    sv = build_table_struct_vocab(tok, vocab_size=len(tok._tokens))
    # OTSL atomic tag detection
    c_otsl = sv.resolve_candidates(2, "<fcel>暂停统计")
    assert c_otsl is not None and c_otsl.tolist()[:7] == [False, True, True, True, True, True, True]
    # HTML cell attribute detection only immediately after <td / ><td, never after </td or plain text
    assert sv.resolve_candidates(7, "<tr><td") is sv.html_td_attr_mask
    assert sv.resolve_candidates(7, "<tr><td>华南</td") is None
    assert sv.resolve_candidates(7, "x ") is None
    # Global multi-row span count digits are intentionally excluded from local 1-patch boundary contrast
    assert sv.resolve_candidates(10, '<td colspan="') is None

    # Orthogonal max-axis contrast:
    # Case 1 (vertical-axis failure: <lcel> idx=3 dropped under S_v, NOT under S_h)
    p_s = torch.full((14,), 1e-4)
    p_s[2] = 0.85  # wrong <ecel>
    p_s[3] = 0.148  # true <lcel>
    p_h = p_s.clone()
    p_h[2], p_h[3] = 0.70, 0.29  # horizontal kernel has wrong sign
    p_v = p_s.clone()
    p_v[2], p_v[3] = 0.87, 0.03  # vertical kernel collapses <lcel>

    lg_s, lg_h, lg_v = torch.log(p_s), torch.log(p_h), torch.log(p_v)
    nxt_h, _ = bounded_structural_contrast_step(lg_s, lg_h, lg_v, sv.otsl_mask, struct_mode="horizontal", alpha_struct=2.0, eps_struct=1e-2)
    nxt_max, chg_max = bounded_structural_contrast_step(lg_s, lg_h, lg_v, sv.otsl_mask, struct_mode="max", alpha_struct=2.0, eps_struct=1e-2)
    assert nxt_h == 2  # horizontal alone fails
    assert nxt_max == 3 and chg_max is True  # orthogonal max rescues <lcel>

    # Case 2 (horizontal-axis failure: <nl> idx=6 dropped under S_h, NOT under S_v)
    p_s2 = torch.full((14,), 1e-4)
    p_s2[3] = 0.866  # wrong <lcel>
    p_s2[6] = 0.133  # true <nl>
    p_h2 = p_s2.clone()
    p_h2[3], p_h2[6] = 0.998, 0.0019  # horizontal kernel collapses <nl> 70x
    p_v2 = p_s2.clone()
    p_v2[3], p_v2[6] = 0.817, 0.182  # vertical kernel has wrong sign

    lg_s2, lg_h2, lg_v2 = torch.log(p_s2), torch.log(p_h2), torch.log(p_v2)
    nxt_v2, _ = bounded_structural_contrast_step(lg_s2, lg_h2, lg_v2, sv.otsl_mask, struct_mode="vertical", alpha_struct=2.0, eps_struct=1e-2)
    nxt_max2, chg_max2 = bounded_structural_contrast_step(lg_s2, lg_h2, lg_v2, sv.otsl_mask, struct_mode="max", alpha_struct=2.0, eps_struct=1e-2)
    assert nxt_v2 == 3  # vertical alone fails
    assert nxt_max2 == 6 and chg_max2 is True  # orthogonal max rescues <nl>

    # Exact argmax parity between online OACD and offline OASD spatial_target_log_probs
    dist_lp = spatial_target_log_probs(
        lg_s.view(1, 1, -1),
        lg_h.view(1, 1, -1),
        alpha=0.0,
        ref_logits_vertical=lg_v.view(1, 1, -1),
        struct_mask=sv.otsl_mask,
        struct_mode="max",
        alpha_struct=2.0,
        eps_struct=1e-2,
        min_prob_struct=5e-3,
        rel_plausibility_struct=0.0,
    )
    assert int(dist_lp[0, 0].argmax().item()) == nxt_max

    # Moire denoising protection: relative plausibility (beta=0.10) blocks 5.8% tail noise vs 91.5% top-1,
    # and geometric mean blocks single-axis contradiction (g_h > 0, g_v < 0)
    p_s3 = torch.full((14,), 1e-4)
    p_s3[3], p_s3[2] = 0.9148, 0.0585
    p_h3, p_v3 = p_s3.clone(), p_s3.clone()
    p_h3[3], p_h3[2] = 0.9455, 0.0252
    p_v3[3], p_v3[2] = 0.9855, 0.0066
    nxt_prot, chg_prot = bounded_structural_contrast_step(
        torch.log(p_s3), torch.log(p_h3), torch.log(p_v3), sv.otsl_mask,
        struct_mode="mean", alpha_struct=1.5, eps_struct=2e-2, rel_plausibility_struct=0.10,
    )
    assert nxt_prot == 3 and chg_prot is False

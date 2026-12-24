"""Unit tests for 1D Horizontal Neighbor-Contrastive Decoding (HNCD)."""

import torch

from ocr_mech.interventions.spatial_contrast import (
    bounded_spatial_contrast_step,
    build_multichar_mask,
    horizontal_hollow_neighbors,
)


class _DummyTokenizer:
    all_special_ids = [0]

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


def test_horizontal_hollow_neighbors_exact_1d_average():
    # Grid height=2, width=4, dim=1: row 0 = [0, 10, 20, 30], row 1 = [1, 2, 3, 4]
    v = torch.tensor([[0.0], [10.0], [20.0], [30.0], [1.0], [2.0], [3.0], [4.0]])
    out = horizontal_hollow_neighbors(v, gh=2, gw=4).squeeze(-1).tolist()
    # Replicate boundary padding:
    # row 0: [0.5*(0+10)=5, 0.5*(0+20)=10, 0.5*(10+30)=20, 0.5*(20+30)=25]
    # row 1: [0.5*(1+2)=1.5, 0.5*(1+3)=2.0, 0.5*(2+4)=3.0, 0.5*(3+4)=3.5]
    assert out == [5.0, 10.0, 20.0, 25.0, 1.5, 2.0, 3.0, 3.5]


def test_horizontal_hollow_no_vertical_bleed():
    # Constant rows should remain completely untouched (zero cross-row mixing!)
    v = torch.cat([torch.full((5, 3), 100.0), torch.full((5, 3), -50.0)], dim=0)
    out = horizontal_hollow_neighbors(v, gh=2, gw=5)
    assert torch.allclose(out, v)


def test_bounded_contrast_identity_at_alpha_zero():
    lg_s = torch.tensor([1.0, 5.0, 2.0, -1.0])
    lg_d = torch.tensor([10.0, 0.0, 0.0, 0.0])
    nxt, chg = bounded_spatial_contrast_step(lg_s, lg_d, alpha=0.0, eps=1e-3)
    assert nxt == 1 and chg is False


def test_bounded_contrast_respects_multichar_mask():
    # Token 0 is single-char top-1 -> must NOT be modified even when lg_d favors it heavily
    lg_s = torch.tensor([3.0, 2.5, 0.0])
    lg_d = torch.tensor([10.0, -5.0, 0.0])
    mc_mask = torch.tensor([False, True, True])
    nxt, chg = bounded_spatial_contrast_step(lg_s, lg_d, alpha=3.0, eps=1e-3, multichar_mask=mc_mask)
    assert nxt == 0 and chg is False


def test_bounded_contrast_flips_prior_overwrite_without_tail_blowup():
    # Prior token 0 (multi-char): p_s=0.80, p_d=0.99 (rises under smoothing!)
    # Visual token 1: p_s=0.19, p_d=0.005 (drops under smoothing!)
    # Noise token 2: p_s=0.001, p_d=1e-7 (tiny tail -> bounded by eps=1e-3!)
    p_s = torch.tensor([0.80, 0.19, 0.001, 0.009])
    p_d = torch.tensor([0.99, 0.005, 1e-7, 0.0049999])
    lg_s = torch.log(p_s)
    lg_d = torch.log(p_d)
    mc_mask = torch.tensor([True, True, True, True])
    nxt, chg = bounded_spatial_contrast_step(lg_s, lg_d, alpha=3.0, eps=1e-3, multichar_mask=mc_mask)
    assert nxt == 1 and chg is True

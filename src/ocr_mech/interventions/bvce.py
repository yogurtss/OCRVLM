"""Bayesian Visual-Evidence Cross-Examination (BVCE) for frozen autoregressive OCR-VLMs.

Unifies training-free mitigation across Table Structure, Math Formula, and Text OCR by
combining mechanistically complementary counterfactual proposals with single-pass
Prior-Discounted Bayesian Visual Verification:

    J_lambda(Y | V) = (1/|Y|) sum_t [ log P(y_t | V, Y_{<t}) - lambda * log P(y_t | empty, Y_{<t}) ]
                    = (1 - lambda) * mean_log_P(Y | V) + lambda * mean_PMI(V; Y)

At the parameter-free midpoint lambda = 0.5, J_0.5 equally weights:
  1. Global 2D visual-structural coherence log P(Y | V) — rejecting myopic 1-step
     smoothing-inversion cascades on camera-degraded (Real5) tables;
  2. Bayesian visual information gain PMI(V; Y) — accepting genuine local visual-evidence
     fixes that pure likelihood (lambda = 0) rejects due to strong language/history priors.

Key systems properties:
  - Zero-Drift Batch=1 primary decoding on Table (eliminating Batch=2/3 BF16 GEMM drift);
  - Exact Prefix-Sharing Lazy Forking for both DSHA+ and OACD-Mean table proposals (zero
    redundant decode when no structural flip is mathematically possible);
  - Parallel teacher-forced prefill verification (~15 ms/candidate) using the exact same
    frozen VLM weights (zero external verifier, zero training, all hooks removed in finally).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from .dual_channel import (
    DualChannelConfig,
    _replay_suffix_layers_with_mask,
    build_dsha_attention_mask,
    dsha_select_token,
    generate_dual_channel,
    resolve_layer_indices,
)
from .spatial_contrast import (
    TableStructVocab,
    bounded_spatial_contrast_step,
    bounded_structural_contrast_step,
    build_reference_grid,
    resolve_eos_ids,
)


@dataclass
class BVCEConfig:
    """Configuration for Bayesian Visual-Evidence Cross-Examination (BVCE / C3E)."""

    # Bayesian Prior-Discounted Visual Likelihood weight:
    # lambda = 0.0 -> pure log-likelihood (Best-of-N control)
    # lambda = 0.5 -> exact theoretical midpoint: 0.5 * log P(Y|V) + 0.5 * PMI(V; Y)
    pmi_lambda: float = 0.5

    # Verification mode:
    # - "c3e": Causal Consequence Cross-Examination (Decision-Point Bayesian PMI at t* +
    #          Downstream pure visual-conditioned coherence for t > t*, with Bayes-factor margin)
    # - "global": Full-sequence mean J_lambda(Y | V)
    verify_mode: str = "c3e"
    downstream_weight: float = 1.0
    accept_margin: float = 0.5  # Bayes-factor margin in nats (exp(0.5) ~= 1.65x evidence)

    # Proposal channels for Table Structure
    enable_dsha_proposal: bool = True
    enable_oacd_proposal: bool = True

    # DSHA+ parameters (Channel 1: late-layer distant-history replay)
    dsha_cut_layer: int | None = None
    dsha_cut_ratio: float = 2.0 / 3.0
    dsha_window: int = 4
    dsha_beta: float = 0.5
    dsha_min_prob: float = 0.005
    dsha_min_ite: float = 1.5
    dsha_max_diff_clip: float = 5.0

    # OACD-Mean parameters (Channel 2b: orthogonal 2D spatial boundary contrast)
    oacd_alpha_struct: float = 1.5
    oacd_eps_struct: float = 0.02
    oacd_min_prob_struct: float = 0.005
    oacd_rel_plausibility_struct: float = 0.10
    oacd_alpha_lex: float = 2.2
    oacd_eps_lex: float = 2e-4
    oacd_top_k: int = 16
    oacd_min_prob_lex: float = 8e-4
    oacd_max_gain_clip: float = 5.0

    # MV-HLC parameters (Channel 2a: text OCR with mid-layer visual readout verification)
    mv_gate_tau: float = -1.5


@dataclass
class BVCEScore:
    """Decomposed sequence-level Bayesian visual verification metrics."""

    full_mean: float
    blind_mean: float
    pmi_mean: float
    objective: float
    n_tokens: int


def compute_c3e_gain(
    lp_full_base: torch.Tensor,
    lp_blind_base: torch.Tensor,
    ids_base: list[int],
    lp_full_prop: torch.Tensor,
    lp_blind_prop: torch.Tensor,
    ids_prop: list[int],
    *,
    pmi_lambda: float = 0.5,
    downstream_weight: float = 1.0,
) -> tuple[float, float, float, int]:
    """Compute Causal Consequence Cross-Examination (C3E) gain of ``prop`` over ``base``.

    Decomposes the sequence at the exact first divergence step ``t*``:
      1. Decision-Point Bayesian gain at ``t*``:
         ``Delta_dec = [log P(y_prop|V) - lam * log P(y_prop|empty)] - [log P(y_base|V) - lam * log P(y_base|empty)]``
      2. Downstream pure visual-conditioned coherence for ``t > t*`` (NO blind subtraction):
         ``Delta_down = (mean log P(Y_prop[>t*]|V) - mean log P(Y_base[>t*]|V)) * min(N_prop_rem, N_base_rem)``

    Returns ``(total_gain, dec_gain, down_gain, first_diff_idx)``.
    """
    if not ids_base or not ids_prop:
        return 0.0, 0.0, 0.0, 0
    ml = min(len(ids_base), len(ids_prop))
    t0 = 0
    while t0 < ml and ids_base[t0] == ids_prop[t0]:
        t0 += 1
    if t0 == len(ids_base) and t0 == len(ids_prop):
        return 0.0, 0.0, 0.0, t0

    ib = min(t0, int(lp_full_base.numel()) - 1)
    ip = min(t0, int(lp_full_prop.numel()) - 1)
    lam = float(pmi_lambda)
    dec_gain = float(
        (lp_full_prop[ip].float() - lam * lp_blind_prop[ip].float())
        - (lp_full_base[ib].float() - lam * lp_blind_base[ib].float())
    )
    if t0 + 1 < int(lp_full_prop.numel()) and t0 + 1 < int(lp_full_base.numel()):
        rem = min(int(lp_full_prop.numel()) - t0 - 1, int(lp_full_base.numel()) - t0 - 1)
        down_mean = float(lp_full_prop[t0 + 1 :].float().mean() - lp_full_base[t0 + 1 :].float().mean())
        down_gain = down_mean * rem
    else:
        down_gain = 0.0
    total_gain = dec_gain + float(downstream_weight) * down_gain
    return total_gain, dec_gain, down_gain, t0


def compute_bvce_objective(
    lp_full: torch.Tensor,
    lp_blind: torch.Tensor,
    pmi_lambda: float = 0.5,
) -> BVCEScore:
    """Compute decomposed BVCE score J_lambda(Y | V) from per-token visual and blind log-probs."""
    n = int(lp_full.numel())
    if n == 0:
        return BVCEScore(0.0, 0.0, 0.0, 0.0, 0)
    f = lp_full.float()
    b = lp_blind.float()
    full_m = float(f.mean().item())
    blind_m = float(b.mean().item())
    pmi_m = float((f - b).mean().item())
    obj = float((f - float(pmi_lambda) * b).mean().item())
    return BVCEScore(full_mean=full_m, blind_mean=blind_m, pmi_mean=pmi_m, objective=obj, n_tokens=n)


def oacd_lazy_trigger_threshold(rel_plausibility: float, min_prob: float) -> float:
    """Exact upper bound on p_top1 for a plausible OACD runner-up to exist.

    A competitor y_2 can satisfy p(y_2) >= max(min_prob, rel_plausibility * p_top1)
    only if p_top1 + max(min_prob, rel_plausibility * p_top1) <= 1.
    """
    bound_rel = 1.0 / (1.0 + max(0.0, float(rel_plausibility)))
    bound_abs = 1.0 - max(0.0, float(min_prob))
    return min(bound_rel, bound_abs) + 1e-4  # tiny BF16 safety cushion


def _capture_prompt_embeddings(model, lm, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Capture single-ViT-pass prompt inputs_embeds and position_ids cleanly."""
    captured: dict[str, torch.Tensor] = {}

    def cap_hook(mod, args, kwargs):
        captured["inputs_embeds"] = kwargs["inputs_embeds"]
        captured["position_ids"] = kwargs["position_ids"]
        raise StopIteration()

    hk = lm.register_forward_pre_hook(cap_hook, with_kwargs=True)
    try:
        model(**batch, use_cache=False)
    except StopIteration:
        pass
    finally:
        hk.remove()
    return captured["inputs_embeds"], captured["position_ids"]


@torch.inference_mode()
def score_candidate_vectors(
    lm,
    lm_head,
    embed_tok,
    emb_prompt: torch.Tensor,
    pos_prompt: torch.Tensor,
    attn_prompt: torch.Tensor,
    txt_prompt_ids: torch.Tensor,
    cand_ids: list[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-token ``(lp_full, lp_blind)`` via single parallel visual + blind prefill passes (~15 ms)."""
    if not cand_ids:
        z = torch.zeros(0, device=emb_prompt.device)
        return z, z

    device = emb_prompt.device
    id_dtype = txt_prompt_ids.dtype
    prompt_len = int(emb_prompt.shape[1])
    n_c = len(cand_ids)

    c_t = torch.tensor([cand_ids], device=device, dtype=id_dtype)
    c_e = embed_tok(c_t)
    base_pos = (pos_prompt[:, :, -1:] if pos_prompt.ndim == 3 else pos_prompt[:, -1:]) + 1
    offs = torch.arange(n_c, device=device, dtype=pos_prompt.dtype)
    c_pos = base_pos + (offs.view(1, 1, -1) if pos_prompt.ndim == 3 else offs.view(1, -1))
    emb_all = torch.cat([emb_prompt, c_e], dim=1)
    pos_all = torch.cat([pos_prompt, c_pos], dim=-1)
    attn_all = F.pad(attn_prompt, (0, n_c), value=1)

    out_v = lm(inputs_embeds=emb_all, position_ids=pos_all, attention_mask=attn_all, use_cache=False)
    h_pred = out_v.last_hidden_state[0, prompt_len - 1 : prompt_len - 1 + n_c, :]
    tgt = torch.tensor(cand_ids, device=device, dtype=torch.long)
    lp_full = F.log_softmax(lm_head(h_pred).float(), dim=-1).gather(1, tgt.unsqueeze(1)).squeeze(1)

    # Exact blind language/history prior pass (zero visual tokens)
    txt_p_len = int(txt_prompt_ids.shape[1])
    blind_ids = torch.cat([txt_prompt_ids, c_t], dim=1)
    b_len = int(blind_ids.shape[1])
    b_pos = torch.arange(b_len, device=device, dtype=pos_prompt.dtype)
    if pos_prompt.ndim == 3:
        b_pos = b_pos.view(1, 1, -1).expand(pos_prompt.shape[0], 1, -1).contiguous()
    else:
        b_pos = b_pos.view(1, -1)
    b_attn = torch.ones((1, b_len), device=device, dtype=attn_prompt.dtype)
    out_b = lm(inputs_embeds=embed_tok(blind_ids), position_ids=b_pos, attention_mask=b_attn, use_cache=False)
    hb_pred = out_b.last_hidden_state[0, txt_p_len - 1 : txt_p_len - 1 + n_c, :]
    lp_blind = F.log_softmax(lm_head(hb_pred).float(), dim=-1).gather(1, tgt.unsqueeze(1)).squeeze(1)

    return lp_full, lp_blind


@torch.inference_mode()
def score_candidate_bvce(
    lm,
    lm_head,
    embed_tok,
    emb_prompt: torch.Tensor,
    pos_prompt: torch.Tensor,
    attn_prompt: torch.Tensor,
    txt_prompt_ids: torch.Tensor,
    cand_ids: list[int],
    *,
    pmi_lambda: float = 0.5,
) -> BVCEScore:
    """Score a complete candidate token sequence via parallel visual + blind prefill passes (~15 ms)."""
    lp_full, lp_blind = score_candidate_vectors(
        lm, lm_head, embed_tok, emb_prompt, pos_prompt, attn_prompt, txt_prompt_ids, cand_ids
    )
    return compute_bvce_objective(lp_full, lp_blind, pmi_lambda=pmi_lambda)


@torch.inference_mode()
def _decode_base_with_lazy_probes(
    lm,
    lm_head,
    embed_tok,
    emb_prompt: torch.Tensor,
    pos_prompt: torch.Tensor,
    attn_prompt: torch.Tensor,
    id_dtype: torch.dtype,
    eos_ids: set[int],
    struct_vocab: TableStructVocab,
    tokenizer,
    cfg: BVCEConfig,
    max_new_tokens: int,
) -> tuple[list[int], int | None, int | None, int]:
    """Single-stream Batch=1 greedy decode that simultaneously identifies exact lazy-fork steps.

    Returns ``(base_ids, dsha_fork_step, oacd_fork_step, dsha_checks)``:
    - ``base_ids``: 100% bit-exact identical to Batch=1 baseline greedy!
    - ``dsha_fork_step``: first step where DSHA+ would flip (None -> DSHA+ equals baseline!)
    - ``oacd_fork_step``: first OTSL structural step where p_top1 <= oacd_lazy_trigger_threshold
      (None -> OACD-Mean structural step is mathematically guaranteed to make 0 flips!)
    """
    n_layers = len(lm.layers)
    dc_cfg = DualChannelConfig(
        dsha_enabled=cfg.enable_dsha_proposal,
        dsha_cut_layer=cfg.dsha_cut_layer,
        dsha_cut_ratio=cfg.dsha_cut_ratio,
        dsha_window=cfg.dsha_window,
        dsha_beta=cfg.dsha_beta,
        dsha_min_prob=cfg.dsha_min_prob,
        dsha_min_ite=cfg.dsha_min_ite,
        dsha_max_diff_clip=cfg.dsha_max_diff_clip,
        dsha_scope="struct_only",
        dsha_span_only_otsl=True,
        dsha_require_span_repeat=True,
        dsha_protect_layout_anchors=True,
        lex_enabled=False,
    )
    l_cut, _ = resolve_layer_indices(n_layers, dc_cfg)
    device = emb_prompt.device
    prompt_len = int(emb_prompt.shape[1])

    vocab_sz = struct_vocab.otsl_mask.shape[0]
    span_m = torch.zeros(vocab_sz, dtype=torch.bool)
    span_cont_ids: set[int] = set()
    for tag in ("<ecel>", "<lcel>", "<ucel>", "<xcel>"):
        tid = tokenizer.convert_tokens_to_ids(tag) if tokenizer is not None else -1
        if isinstance(tid, int) and 0 <= tid < vocab_sz:
            span_m[tid] = True
            if tag != "<ecel>":
                span_cont_ids.add(tid)

    oacd_p_thresh = oacd_lazy_trigger_threshold(cfg.oacd_rel_plausibility_struct, cfg.oacd_min_prob_struct)
    step_state: dict[str, Any] = {"record": False, "cut_in": None, "cut_kwargs": None}

    def pre_hook(mod, args, kwargs):
        if step_state["record"]:
            step_state["cut_in"] = args[0]
            step_state["cut_kwargs"] = dict(kwargs)

    hk = lm.layers[l_cut].register_forward_pre_hook(pre_hook, with_kwargs=True) if cfg.enable_dsha_proposal else None
    try:
        out = lm(inputs_embeds=emb_prompt, position_ids=pos_prompt, attention_mask=attn_prompt, use_cache=True)
        past = out.past_key_values
        lg = lm_head(out.last_hidden_state[:, -1:, :])[0, 0, :].float()
        cur_pos = (pos_prompt[:, :, -1:] if pos_prompt.ndim == 3 else pos_prompt[:, -1:]) + 1
        run_attn = attn_prompt
        prev_cache_len = prompt_len - 1

        can_dsha = (
            cfg.enable_dsha_proposal
            and hasattr(past, "layers")
            and len(past.layers) == n_layers
            and hasattr(past.layers[0], "keys")
        )

        gen_ids: list[int] = []
        dsha_fork_step: int | None = None
        oacd_fork_step: int | None = None
        dsha_checks = 0

        for step_idx in range(max_new_tokens):
            raw_top1 = int(lg.argmax().item())
            p_top1 = float(F.log_softmax(lg, dim=-1)[raw_top1].exp().item())

            # Check OACD exact mathematical trigger bound on any OTSL structural token
            if oacd_fork_step is None and cfg.enable_oacd_proposal and bool(struct_vocab.otsl_mask[raw_top1]):
                if p_top1 <= oacd_p_thresh:
                    oacd_fork_step = step_idx

            # Check DSHA+ trigger on OTSL span tags until first flip is detected
            if (
                dsha_fork_step is None
                and can_dsha
                and step_idx > 0
                and step_state["cut_in"] is not None
                and bool(span_m[raw_top1])
                and (1.0 - p_top1 >= float(cfg.dsha_min_prob))
            ):
                skip = False
                if raw_top1 in span_cont_ids:
                    masked_len = max(0, len(gen_ids) - int(cfg.dsha_window))
                    if raw_top1 not in gen_ids[:masked_len]:
                        skip = True
                if not skip:
                    add_mask = build_dsha_attention_mask(
                        seq_len=int(run_attn.shape[1]),
                        prompt_len=prompt_len,
                        window=cfg.dsha_window,
                        device=device,
                        dtype=emb_prompt.dtype,
                        mask_mode="distant",
                    )
                    if add_mask is not None:
                        dsha_checks += 1
                        lg_dh = _replay_suffix_layers_with_mask(
                            lm=lm,
                            lm_head=lm_head,
                            past=past,
                            l_cut=l_cut,
                            h_cut_in=step_state["cut_in"],
                            cut_kwargs=step_state["cut_kwargs"],
                            add_mask=add_mask,
                            prev_len=prev_cache_len,
                        )
                        _, chg = dsha_select_token(
                            lg,
                            lg_dh,
                            beta=cfg.dsha_beta,
                            min_prob=cfg.dsha_min_prob,
                            min_ite=cfg.dsha_min_ite,
                            max_diff_clip=cfg.dsha_max_diff_clip,
                            candidate_mask=span_m,
                        )
                        if chg:
                            dsha_fork_step = step_idx

            if raw_top1 in eos_ids:
                break
            gen_ids.append(raw_top1)
            nxt_t = torch.full((1, 1), raw_top1, device=device, dtype=id_dtype)
            run_attn = F.pad(run_attn, (0, 1), value=1)
            prev_cache_len = past.get_seq_length()
            step_state["cut_in"] = None
            step_state["cut_kwargs"] = None
            step_state["record"] = bool(can_dsha and dsha_fork_step is None)
            out = lm(
                inputs_embeds=embed_tok(nxt_t),
                position_ids=cur_pos,
                attention_mask=run_attn,
                past_key_values=past,
                use_cache=True,
            )
            step_state["record"] = False
            cur_pos = cur_pos + 1
            past = out.past_key_values
            lg = lm_head(out.last_hidden_state[:, -1:, :])[0, 0, :].float()

        return gen_ids, dsha_fork_step, oacd_fork_step, dsha_checks
    finally:
        if hk is not None:
            hk.remove()


@torch.inference_mode()
def _fork_dsha_suffix(
    lm,
    lm_head,
    embed_tok,
    emb_prompt: torch.Tensor,
    pos_prompt: torch.Tensor,
    attn_prompt: torch.Tensor,
    id_dtype: torch.dtype,
    prefix_ids: list[int],
    eos_ids: set[int],
    struct_vocab: TableStructVocab,
    tokenizer,
    cfg: BVCEConfig,
    max_new_tokens: int,
) -> list[int]:
    """Prefix-shared Batch=1 DSHA+ (struct_only) decode starting from ``prefix_ids``."""
    n_layers = len(lm.layers)
    l_cut, _ = resolve_layer_indices(
        n_layers,
        DualChannelConfig(dsha_cut_layer=cfg.dsha_cut_layer, dsha_cut_ratio=cfg.dsha_cut_ratio),
    )
    device = emb_prompt.device
    prompt_len = int(emb_prompt.shape[1])

    vocab_sz = struct_vocab.otsl_mask.shape[0]
    span_m = torch.zeros(vocab_sz, dtype=torch.bool)
    span_cont_ids: set[int] = set()
    for tag in ("<ecel>", "<lcel>", "<ucel>", "<xcel>"):
        tid = tokenizer.convert_tokens_to_ids(tag) if tokenizer is not None else -1
        if isinstance(tid, int) and 0 <= tid < vocab_sz:
            span_m[tid] = True
            if tag != "<ecel>":
                span_cont_ids.add(tid)

    # Prefill prompt + prefix_ids[:-1], then feed prefix_ids[-1] with hook so step t=len(prefix_ids) has cut_in!
    gen_ids = list(prefix_ids)
    n_pre = len(gen_ids)
    assert n_pre >= 1, "DSHA fork always occurs at step >= 1"

    if n_pre > 1:
        p_t = torch.tensor([gen_ids[:-1]], device=device, dtype=id_dtype)
        p_e = embed_tok(p_t)
        base_pos = (pos_prompt[:, :, -1:] if pos_prompt.ndim == 3 else pos_prompt[:, -1:]) + 1
        offs = torch.arange(n_pre - 1, device=device, dtype=pos_prompt.dtype)
        p_pos = base_pos + (offs.view(1, 1, -1) if pos_prompt.ndim == 3 else offs.view(1, -1))
        emb_init = torch.cat([emb_prompt, p_e], dim=1)
        pos_init = torch.cat([pos_prompt, p_pos], dim=-1)
        attn_init = F.pad(attn_prompt, (0, n_pre - 1), value=1)
    else:
        emb_init, pos_init, attn_init = emb_prompt, pos_prompt, attn_prompt

    step_state: dict[str, Any] = {"record": False, "cut_in": None, "cut_kwargs": None}

    def pre_hook(mod, args, kwargs):
        if step_state["record"]:
            step_state["cut_in"] = args[0]
            step_state["cut_kwargs"] = dict(kwargs)

    hk = lm.layers[l_cut].register_forward_pre_hook(pre_hook, with_kwargs=True)
    try:
        out_init = lm(inputs_embeds=emb_init, position_ids=pos_init, attention_mask=attn_init, use_cache=True)
        past = out_init.past_key_values
        prev_cache_len = past.get_seq_length()
        cur_pos = (pos_init[:, :, -1:] if pos_init.ndim == 3 else pos_init[:, -1:]) + 1
        run_attn = F.pad(attn_init, (0, 1), value=1)

        last_t = torch.tensor([[gen_ids[-1]]], device=device, dtype=id_dtype)
        step_state["record"] = True
        out = lm(
            inputs_embeds=embed_tok(last_t),
            position_ids=cur_pos,
            attention_mask=run_attn,
            past_key_values=past,
            use_cache=True,
        )
        step_state["record"] = False
        cur_pos = cur_pos + 1
        past = out.past_key_values
        lg = lm_head(out.last_hidden_state[:, -1:, :])[0, 0, :].float()

        for _ in range(n_pre, max_new_tokens):
            raw_top1 = int(lg.argmax().item())
            p_top1 = float(F.log_softmax(lg, dim=-1)[raw_top1].exp().item())
            nxt = raw_top1
            if step_state["cut_in"] is not None and bool(span_m[raw_top1]) and (1.0 - p_top1 >= float(cfg.dsha_min_prob)):
                skip = False
                if raw_top1 in span_cont_ids:
                    masked_len = max(0, len(gen_ids) - int(cfg.dsha_window))
                    if raw_top1 not in gen_ids[:masked_len]:
                        skip = True
                if not skip:
                    add_mask = build_dsha_attention_mask(
                        seq_len=int(run_attn.shape[1]),
                        prompt_len=prompt_len,
                        window=cfg.dsha_window,
                        device=device,
                        dtype=emb_prompt.dtype,
                        mask_mode="distant",
                    )
                    if add_mask is not None:
                        lg_dh = _replay_suffix_layers_with_mask(
                            lm=lm,
                            lm_head=lm_head,
                            past=past,
                            l_cut=l_cut,
                            h_cut_in=step_state["cut_in"],
                            cut_kwargs=step_state["cut_kwargs"],
                            add_mask=add_mask,
                            prev_len=prev_cache_len,
                        )
                        cand_nxt, cand_chg = dsha_select_token(
                            lg,
                            lg_dh,
                            beta=cfg.dsha_beta,
                            min_prob=cfg.dsha_min_prob,
                            min_ite=cfg.dsha_min_ite,
                            max_diff_clip=cfg.dsha_max_diff_clip,
                            candidate_mask=span_m,
                        )
                        if cand_chg:
                            nxt = cand_nxt
            if nxt in eos_ids:
                break
            gen_ids.append(nxt)
            nxt_t = torch.full((1, 1), nxt, device=device, dtype=id_dtype)
            run_attn = F.pad(run_attn, (0, 1), value=1)
            prev_cache_len = past.get_seq_length()
            step_state["cut_in"] = None
            step_state["cut_kwargs"] = None
            step_state["record"] = True
            out = lm(
                inputs_embeds=embed_tok(nxt_t),
                position_ids=cur_pos,
                attention_mask=run_attn,
                past_key_values=past,
                use_cache=True,
            )
            step_state["record"] = False
            cur_pos = cur_pos + 1
            past = out.past_key_values
            lg = lm_head(out.last_hidden_state[:, -1:, :])[0, 0, :].float()
        return gen_ids
    finally:
        hk.remove()


@torch.inference_mode()
def _fork_oacd_mean_suffix(
    lm,
    lm_head,
    embed_tok,
    emb_prompt: torch.Tensor,
    pos_prompt: torch.Tensor,
    attn_prompt: torch.Tensor,
    vis_idx: torch.Tensor,
    gh: int,
    gw: int,
    id_dtype: torch.dtype,
    prefix_ids: list[int],
    eos_ids: set[int],
    multichar_mask: torch.Tensor | None,
    continuation_tables: tuple[torch.Tensor, torch.Tensor] | None,
    struct_vocab: TableStructVocab,
    tokenizer,
    cfg: BVCEConfig,
    max_new_tokens: int,
) -> tuple[list[int], int]:
    """Prefix-shared Batch=3 OACD-Mean decode starting from ``prefix_ids`` (reuses emb_prompt, zero extra ViT)."""
    device = emb_prompt.device
    v_sharp = emb_prompt[0, vis_idx, :]
    emb_h = emb_prompt.clone()
    emb_h[0, vis_idx, :] = build_reference_grid(v_sharp, gh, gw, "horizontal", dilation=1)
    emb_v = emb_prompt.clone()
    emb_v[0, vis_idx, :] = build_reference_grid(v_sharp, gh, gw, "vertical", dilation=1)

    run_emb = torch.cat([emb_prompt, emb_h, emb_v], dim=0)
    pos_dim = 1 if pos_prompt.ndim == 3 else 0
    run_pos = torch.cat([pos_prompt, pos_prompt, pos_prompt], dim=pos_dim)
    run_attn = torch.cat([attn_prompt, attn_prompt, attn_prompt], dim=0)

    gen_ids = list(prefix_ids)
    n_pre = len(gen_ids)
    if n_pre > 0:
        p_t = torch.tensor([gen_ids], device=device, dtype=id_dtype).expand(3, -1)
        p_e = embed_tok(p_t)
        base_pos = (pos_prompt[:, :, -1:] if pos_prompt.ndim == 3 else pos_prompt[:, -1:]) + 1
        offs = torch.arange(n_pre, device=device, dtype=pos_prompt.dtype)
        p_pos1 = base_pos + (offs.view(1, 1, -1) if pos_prompt.ndim == 3 else offs.view(1, -1))
        p_pos = torch.cat([p_pos1, p_pos1, p_pos1], dim=pos_dim)
        run_emb = torch.cat([run_emb, p_e], dim=1)
        run_pos = torch.cat([run_pos, p_pos], dim=-1)
        run_attn = F.pad(run_attn, (0, n_pre), value=1)
        cur_pos1 = p_pos1[:, :, -1:] + 1 if pos_prompt.ndim == 3 else p_pos1[:, -1:] + 1
    else:
        cur_pos1 = (pos_prompt[:, :, -1:] if pos_prompt.ndim == 3 else pos_prompt[:, -1:]) + 1

    out = lm(inputs_embeds=run_emb, position_ids=run_pos, attention_mask=run_attn, use_cache=True)
    past = out.past_key_values
    lg = lm_head(out.last_hidden_state[:, -1:, :])[:, 0, :].float()

    alpha_len_tbl = continuation_tables[0] if continuation_tables is not None else None
    lead_space_tbl = continuation_tables[1] if continuation_tables is not None else None
    recent_text = tokenizer.decode(gen_ids[-16:], skip_special_tokens=False)[-32:] if (tokenizer and gen_ids) else ""
    flips = 0

    for _ in range(n_pre, max_new_tokens):
        raw_top1 = int(lg[0].argmax().item())
        struct_cands = struct_vocab.resolve_candidates(raw_top1, recent_text)
        if struct_cands is not None:
            nxt, chg = bounded_structural_contrast_step(
                lg[0],
                lg[1],
                lg[2],
                struct_cands,
                struct_mode="mean",
                alpha_struct=cfg.oacd_alpha_struct,
                eps_struct=cfg.oacd_eps_struct,
                min_prob_struct=cfg.oacd_min_prob_struct,
                rel_plausibility_struct=cfg.oacd_rel_plausibility_struct,
                max_gain_clip=cfg.oacd_max_gain_clip,
            )
        else:
            nxt, chg = bounded_spatial_contrast_step(
                lg[0],
                lg[1],
                alpha=cfg.oacd_alpha_lex,
                eps=cfg.oacd_eps_lex,
                multichar_mask=multichar_mask,
                top_k=cfg.oacd_top_k,
                min_prob=cfg.oacd_min_prob_lex,
                max_gain_clip=cfg.oacd_max_gain_clip,
                non_expanding_bpe=True,
                preserve_leading_space=True,
                alpha_len_table=alpha_len_tbl,
                leading_space_table=lead_space_tbl,
            )
        if chg:
            flips += 1
        if nxt in eos_ids:
            break
        gen_ids.append(nxt)
        if tokenizer is not None:
            recent_text = (recent_text + tokenizer.decode([nxt], skip_special_tokens=False))[-32:]

        nxt_t = torch.full((3, 1), nxt, device=device, dtype=id_dtype)
        nxt_pos = torch.cat([cur_pos1, cur_pos1, cur_pos1], dim=pos_dim)
        cur_pos1 = cur_pos1 + 1
        run_attn = F.pad(run_attn, (0, 1), value=1)
        out = lm(
            inputs_embeds=embed_tok(nxt_t),
            position_ids=nxt_pos,
            attention_mask=run_attn,
            past_key_values=past,
            use_cache=True,
        )
        past = out.past_key_values
        lg = lm_head(out.last_hidden_state[:, -1:, :])[:, 0, :].float()

    return gen_ids, flips


@torch.inference_mode()
def generate_bvce(
    model,
    batch: dict,
    eos_token_id: int | set[int],
    multichar_mask: torch.Tensor | None,
    cfg: BVCEConfig,
    *,
    max_new_tokens: int = 512,
    merge_size: int | None = None,
    tokenizer=None,
    continuation_tables: tuple[torch.Tensor, torch.Tensor] | None = None,
    struct_vocab: TableStructVocab | None = None,
    task: str = "text",
) -> tuple[list[int], dict[str, Any]]:
    """Run unified Bayesian Visual-Evidence Cross-Examination (BVCE) across Table, Formula, and OCR.

    - ``task == 'table'``: Zero-Drift Batch=1 Base + Exact Prefix-Sharing Lazy Forking
      (DSHA+ and OACD-Mean) + Parallel Bayesian Prior-Discounted Visual Verification J_lambda(Y | V).
    - ``task == 'formula'``: DS-DCD+ with lexical contrast and LaTeX layout anchor protection.
    - ``task == 'text'``: Unified DS-DCD+ (MV-HLC mid-layer verified horizontal lexical contrast + DSHA+).
    """
    eos_ids = resolve_eos_ids(model=model, tokenizer=tokenizer, extra_eos=eos_token_id)

    if task != "table" or struct_vocab is None:
        dc_cfg = DualChannelConfig(
            dsha_enabled=cfg.enable_dsha_proposal,
            dsha_cut_layer=cfg.dsha_cut_layer,
            dsha_cut_ratio=cfg.dsha_cut_ratio,
            dsha_window=cfg.dsha_window,
            dsha_beta=cfg.dsha_beta,
            dsha_min_prob=cfg.dsha_min_prob,
            dsha_min_ite=cfg.dsha_min_ite,
            dsha_max_diff_clip=cfg.dsha_max_diff_clip,
            dsha_scope="non_lexical",
            dsha_require_span_repeat=True,
            dsha_protect_layout_anchors=True,
            dsha_guard_cosmetic_latex=True,
            # Full DS-DCD+ on both text and formula (with protect_latex_commands=True for embedded words in formulas!)
            lex_enabled=True,
            alpha_lex=cfg.oacd_alpha_lex,
            eps_lex=cfg.oacd_eps_lex,
            mv_verify_enabled=True,
            mv_gate_tau=cfg.mv_gate_tau,
            protect_latex_commands=True,
        )
        gids, st = generate_dual_channel(
            model,
            batch,
            eos_ids,
            multichar_mask,
            dc_cfg,
            max_new_tokens=max_new_tokens,
            merge_size=merge_size,
            tokenizer=tokenizer,
            continuation_tables=continuation_tables,
            struct_vocab=None,
            task=task,
        )
        return gids, st

    # --- TABLE TASK: Zero-Drift Batch=1 + Lazy Prefix-Shared Proposals + BVCE Verification ---
    img_tok_id = model.config.image_token_id
    if merge_size is None:
        vcfg = model.config.vision_config
        merge_size = getattr(vcfg, "spatial_merge_size", None) or getattr(vcfg, "merge_size", 2)
    grid = batch["image_grid_thw"][0].tolist()
    gh, gw = int(grid[1] // merge_size), int(grid[2] // merge_size)
    vis_idx = (batch["input_ids"][0] == img_tok_id).nonzero().flatten()
    keep_txt = batch["input_ids"][0] != img_tok_id
    txt_prompt_ids = batch["input_ids"][:, keep_txt]

    lm = model.model.language_model
    lm_head = model.get_output_embeddings()
    embed_tok = lm.embed_tokens
    id_dtype = batch["input_ids"].dtype

    # Single ViT encoding shared across ALL proposals and BVCE verification!
    emb_prompt, pos_prompt = _capture_prompt_embeddings(model, lm, batch)
    attn_prompt = batch["attention_mask"]

    # 1. Zero-drift Batch=1 Base + exact lazy trigger detection
    base_ids, dsha_fork, oacd_fork, dsha_checks = _decode_base_with_lazy_probes(
        lm=lm,
        lm_head=lm_head,
        embed_tok=embed_tok,
        emb_prompt=emb_prompt,
        pos_prompt=pos_prompt,
        attn_prompt=attn_prompt,
        id_dtype=id_dtype,
        eos_ids=eos_ids,
        struct_vocab=struct_vocab,
        tokenizer=tokenizer,
        cfg=cfg,
        max_new_tokens=max_new_tokens,
    )

    candidates: list[tuple[str, list[int]]] = [("base", base_ids)]
    seen_seqs: set[tuple[int, ...]] = {tuple(base_ids)}

    # 2. Lazy Prefix-Shared DSHA+ fork (ONLY when DSHA+ actually triggers a flip!)
    if cfg.enable_dsha_proposal and dsha_fork is not None and dsha_fork > 0:
        dsha_ids = _fork_dsha_suffix(
            lm=lm,
            lm_head=lm_head,
            embed_tok=embed_tok,
            emb_prompt=emb_prompt,
            pos_prompt=pos_prompt,
            attn_prompt=attn_prompt,
            id_dtype=id_dtype,
            prefix_ids=base_ids[:dsha_fork],
            eos_ids=eos_ids,
            struct_vocab=struct_vocab,
            tokenizer=tokenizer,
            cfg=cfg,
            max_new_tokens=max_new_tokens,
        )
        t_d = tuple(dsha_ids)
        if t_d not in seen_seqs:
            seen_seqs.add(t_d)
            candidates.append(("dsha", dsha_ids))

    # 3. Lazy Prefix-Shared OACD-Mean fork (ONLY when p_top1 <= exact mathematical bound!)
    oacd_flips = 0
    if cfg.enable_oacd_proposal and oacd_fork is not None:
        oacd_ids, oacd_flips = _fork_oacd_mean_suffix(
            lm=lm,
            lm_head=lm_head,
            embed_tok=embed_tok,
            emb_prompt=emb_prompt,
            pos_prompt=pos_prompt,
            attn_prompt=attn_prompt,
            vis_idx=vis_idx,
            gh=gh,
            gw=gw,
            id_dtype=id_dtype,
            prefix_ids=base_ids[:oacd_fork],
            eos_ids=eos_ids,
            multichar_mask=multichar_mask,
            continuation_tables=continuation_tables,
            struct_vocab=struct_vocab,
            tokenizer=tokenizer,
            cfg=cfg,
            max_new_tokens=max_new_tokens,
        )
        t_o = tuple(oacd_ids)
        if t_o not in seen_seqs:
            seen_seqs.add(t_o)
            candidates.append(("oacd", oacd_ids))

    stats: dict[str, Any] = {
        "n_candidates": len(candidates),
        "dsha_fork": -1 if dsha_fork is None else int(dsha_fork),
        "oacd_fork": -1 if oacd_fork is None else int(oacd_fork),
        "dsha_checks": int(dsha_checks),
        "oacd_flips": int(oacd_flips),
        "selected": "base",
        "triggers": 0,
    }

    # Short-circuit: if all proposals agree with Batch=1 Base -> 0 verification cost, 100% zero drift!
    if len(candidates) == 1:
        return base_ids, stats

    # 4. Single-pass parallel Bayesian Visual-Evidence Cross-Examination (C3E or Global)
    best_name = "base"
    best_ids = base_ids
    cand_scores: dict[str, float] = {}

    if cfg.verify_mode.lower() == "c3e":
        vecs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for cname, cids in candidates:
            vecs[cname] = score_candidate_vectors(
                lm=lm,
                lm_head=lm_head,
                embed_tok=embed_tok,
                emb_prompt=emb_prompt,
                pos_prompt=pos_prompt,
                attn_prompt=attn_prompt,
                txt_prompt_ids=txt_prompt_ids,
                cand_ids=cids,
            )
        fb, bb = vecs["base"]
        best_gain = float(cfg.accept_margin)
        cand_scores["base"] = 0.0
        for cname, cids in candidates:
            if cname == "base":
                continue
            fp, bp = vecs[cname]
            tot_g, dec_g, down_g, _ = compute_c3e_gain(
                fb,
                bb,
                base_ids,
                fp,
                bp,
                cids,
                pmi_lambda=cfg.pmi_lambda,
                downstream_weight=cfg.downstream_weight,
            )
            cand_scores[cname] = round(tot_g, 4)
            if tot_g > best_gain:
                best_gain = tot_g
                best_name = cname
                best_ids = cids
    else:
        best_obj = float("-inf")
        for cname, cids in candidates:
            sc = score_candidate_bvce(
                lm=lm,
                lm_head=lm_head,
                embed_tok=embed_tok,
                emb_prompt=emb_prompt,
                pos_prompt=pos_prompt,
                attn_prompt=attn_prompt,
                txt_prompt_ids=txt_prompt_ids,
                cand_ids=cids,
                pmi_lambda=cfg.pmi_lambda,
            )
            cand_scores[cname] = round(sc.objective, 5)
            if sc.objective > best_obj:
                best_obj = sc.objective
                best_name = cname
                best_ids = cids

    stats["selected"] = best_name
    stats["triggers"] = int(best_name != "base")
    stats["cand_scores"] = cand_scores
    return best_ids, stats

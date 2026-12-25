"""Depth-Stratified Dual-Channel Debiasing (DS-DCD) for frozen autoregressive OCR-VLMs.

Unifies training-free mitigation across OCR, Table Structure, and Formula Recognition
by directly targeting the two mechanistically distinct late-layer prior-override channels:

1. **Channel 1 — Depth-Scoped History Attenuation / Contrast (DSHA)**:
   Preserves full decoded history in early/mid layers ``0 .. L_cut - 1`` so 2D visual
   cursor localization remains intact, and masks distant decoded tokens ``Y_{<t-w}``
   ONLY in late layers ``L_cut .. L - 1`` via bit-exact suffix-layer replay on the
   existing KV cache (zero extra ViT pass, zero visual smoothing, zero polarity inversion).
   Short-circuits whenever ``p_s(top1) > 1 - dsha_min_prob``.

2. **Channel 2 — Mid-Layer-Verified Horizontal Lexical Contrast (MV-HLC)**:
   Applies 1D horizontal neighbor contrast ``S_h(V)`` with BPE subword constraints on
   regular multi-character lexical tokens (excluding LaTeX backslash/environment markup),
   verified against the model's free mid-layer visual readout ``h^{(L_vis)}`` to reject
   smoothing/denoising polarity-inversion flips on degraded or handwritten text.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

import torch
import torch.nn.functional as F

from .spatial_contrast import (
    TableStructVocab,
    bounded_spatial_contrast_step,
    build_reference_grid,
    resolve_eos_ids,
)

_LATEX_CTRL_RE = re.compile(r"\\(?:(?:begin|end|operatorname\*?|mathrm|mathbf|mathcal|mathbb|mathsf|mathtt|boldsymbol)\{)?$")
_COSMETIC_STRIP_RE = re.compile(r"[\s{}]+")


def is_latex_control_context(recent_text: str) -> bool:
    """Return True if the next token continues a LaTeX command name or environment tag."""
    if not recent_text:
        return False
    return _LATEX_CTRL_RE.search(recent_text[-24:]) is not None


def is_cosmetic_latex_flip(old_piece: str, new_piece: str) -> bool:
    """Return True if swapping ``old_piece`` to ``new_piece`` is purely cosmetic whitespace/bracing."""
    a = _COSMETIC_STRIP_RE.sub("", old_piece)
    b = _COSMETIC_STRIP_RE.sub("", new_piece)
    if not a or not b:
        return True
    return a == b


def is_layout_anchor_token(piece: str) -> bool:
    """Return True for LaTeX backslash/alignment/newline layout control tokens (e.g. ``\\\\``, ``\\quad``, ``&``)."""
    if not piece:
        return True
    return ("\\" in piece) or ("&" in piece) or ("\n" in piece)


@dataclass
class DualChannelConfig:
    """Configuration for Depth-Stratified Dual-Channel Debiasing (DS-DCD)."""

    # Channel 1: Depth-Scoped History Attenuation / Contrast (DSHA)
    dsha_enabled: bool = True
    dsha_cut_layer: int | None = None  # None -> round(2/3 * n_layers), i.e., 12 for 18L
    dsha_cut_ratio: float = 2.0 / 3.0
    dsha_window: int = 4
    dsha_beta: float = 0.5
    dsha_min_prob: float = 0.005
    dsha_rel_plausibility: float = 0.0
    dsha_min_ite: float = 1.5  # Min causal history log-odds shift ITE(y, top1) in nats (>= 1.5)
    dsha_max_diff_clip: float = 5.0
    dsha_scope: str = "non_lexical"  # "all" | "non_lexical" | "struct_and_formula" | "struct_only"
    dsha_mask_mode: str = "distant"  # "distant" (standard) | "recent_control" (falsification control)
    dsha_row_aligned_window: bool = False  # Fixed local window w=4 preserves cross-column context cleanly
    dsha_span_only_otsl: bool = True  # On OTSL tables, restrict DSHA swaps to non-content span tags {<ecel>,<lcel>,<ucel>,<xcel>}
    dsha_require_span_repeat: bool = True  # Causal necessity: span-continuation {<lcel>,<ucel>,<xcel>} must appear in masked Y_{<t-w}
    dsha_protect_layout_anchors: bool = True  # Preserve EOS and LaTeX layout/macro anchors (\\, \quad, \end, &)
    dsha_guard_cosmetic_latex: bool = True  # Prevent purely cosmetic whitespace / redundant '{' style drift in formulas

    # Channel 2: Mid-Layer-Verified Horizontal Lexical Contrast (MV-HLC)
    lex_enabled: bool = True
    alpha_lex: float = 2.2
    eps_lex: float = 2e-4
    lex_reference_mode: str = "horizontal"
    lex_dilation: int = 1
    lex_top_k: int = 16
    lex_min_prob: float = 8e-4
    lex_max_gain_clip: float = 5.0
    non_expanding_bpe: bool = True
    preserve_leading_space: bool = True
    block_midword_space: bool = True
    verify_prefix_split: bool = True
    continuation_min_prob: float = 5e-3
    protect_latex_commands: bool = True

    # Mid-layer visual readout verification for MV-HLC (free from existing forward pass)
    mv_verify_enabled: bool = True
    mv_layers: tuple[int, ...] | None = None  # None -> (l_cut, min(l_cut + 1, n_layers - 1))
    mv_gate_tau: float = -1.5  # Unified 1.5-nat evidence scale: veto flip if mid-layer contradicts by > 1.5 nats
    mv_score_weight: float = 0.0  # Optional additive mid-layer weight in lexical contrast score


def resolve_layer_indices(n_layers: int, cfg: DualChannelConfig) -> tuple[int, tuple[int, ...]]:
    """Resolve DSHA cutoff layer and mid-layer visual readout indices at runtime."""
    if n_layers <= 0:
        raise ValueError(f"Expected positive n_layers, got {n_layers}")
    if cfg.dsha_cut_layer is not None:
        l_cut = max(0, min(int(cfg.dsha_cut_layer), n_layers - 1))
    else:
        l_cut = max(0, min(int(round(cfg.dsha_cut_ratio * n_layers)), n_layers - 1))

    if cfg.mv_layers is not None:
        vis_layers = tuple(sorted({max(0, min(int(l), n_layers - 1)) for l in cfg.mv_layers}))
    else:
        # Use boundary layer L* (e.g., L12) BEFORE late-layer prior override (L13+)
        vis_layers = (min(l_cut, n_layers - 1),)
    return l_cut, vis_layers


def build_dsha_attention_mask(
    seq_len: int,
    prompt_len: int,
    window: int,
    device: torch.device,
    dtype: torch.dtype,
    mask_mode: str = "distant",
) -> torch.Tensor | None:
    """Build 4D additive mask ``(1, 1, 1, seq_len)`` masking distant decoded tokens ``Y_{<t-w}``.

    Returns ``None`` if no decoded tokens fall outside the local window (i.e. nothing to mask).
    """
    n_dec = seq_len - prompt_len
    if n_dec <= max(0, int(window)):
        return None
    mask_1d = torch.ones(seq_len, device=device, dtype=torch.bool)
    if mask_mode == "distant":
        end_mask = seq_len - max(0, int(window))
        if end_mask <= prompt_len:
            return None
        mask_1d[prompt_len:end_mask] = False
    elif mask_mode == "recent_control":
        # Mechanistic falsification control: mask the same number of *recent* tokens (except self)
        n_mask = n_dec - max(0, int(window))
        start_c = max(prompt_len, seq_len - 1 - n_mask)
        if start_c >= seq_len - 1:
            return None
        mask_1d[start_c : seq_len - 1] = False
    else:
        raise ValueError(f"Unsupported dsha_mask_mode: {mask_mode!r}")

    min_val = torch.finfo(dtype).min
    add_mask = torch.where(
        mask_1d,
        torch.zeros(1, device=device, dtype=dtype),
        torch.full((1,), min_val, device=device, dtype=dtype),
    )
    return add_mask.view(1, 1, 1, seq_len)


def dsha_select_token(
    logits_sharp: torch.Tensor,
    logits_dehist: torch.Tensor,
    *,
    beta: float = 0.5,
    min_prob: float = 0.005,
    rel_plausibility: float = 0.0,
    min_ite: float = 1.5,
    max_diff_clip: float = 5.0,
    candidate_mask: torch.Tensor | None = None,
) -> tuple[int, bool]:
    """Select next token using bounded History-Contrastive scoring with Causal ITE gating.

    For each plausible candidate ``y != top1``, computes the Individual Treatment Effect
    (causal log-odds shift induced by distant history ``Y_{<t-w}`` in late layers):

        ITE_hist(y, top1) = (lp_dehist(y) - lp_dehist(top1)) - (lp_s(y) - lp_s(top1))

    Only candidates with ``ITE_hist(y, top1) >= min_ite`` are eligible to override ``top1``,
    eliminating knife-edge flips on borderless or ambiguous regions with negligible history bias.
    """
    lp_s = F.log_softmax(logits_sharp.float(), dim=-1)
    top1 = int(lp_s.argmax().item())
    p_s = lp_s.exp()

    lp_d = F.log_softmax(logits_dehist.float(), dim=-1)
    diff = lp_d - lp_s
    ite = diff - diff[top1]  # Exact (lp_d(y)-lp_d(top1)) - (lp_s(y)-lp_s(top1))
    if max_diff_clip > 0.0:
        diff = diff.clamp(min=-float(max_diff_clip), max=float(max_diff_clip))
    score = lp_d + float(beta) * diff

    valid = p_s >= float(min_prob)
    if rel_plausibility > 0.0:
        valid = valid & (p_s >= float(rel_plausibility) * p_s[top1])
    if min_ite > 0.0:
        valid = valid & (ite >= float(min_ite))
    if candidate_mask is not None:
        valid = valid & candidate_mask.to(score.device)
    valid = valid.clone()
    valid[top1] = True
    score = score.masked_fill(~valid, float("-inf"))

    nxt = int(score.argmax().item())
    return nxt, (nxt != top1)


def _replay_suffix_layers_with_mask(
    lm,
    lm_head,
    past,
    l_cut: int,
    h_cut_in: torch.Tensor,
    cut_kwargs: dict[str, Any],
    add_mask: torch.Tensor,
    prev_len: int,
) -> torch.Tensor:
    """Bit-exact replay of ``lm.layers[l_cut:]`` on slot 0 with a custom 4D attention mask.

    Temporarily trims the last step's KV entry in layers ``l_cut .. L-1`` to ``prev_len``,
    runs the suffix layers, and unconditionally restores the exact original KV slices in
    a ``finally`` block.
    """
    n_layers = len(lm.layers)
    saved_kv: list[tuple[int, torch.Tensor, torch.Tensor]] = []
    try:
        for l_idx in range(l_cut, n_layers):
            layer_cache = past.layers[l_idx]
            saved_kv.append(
                (
                    l_idx,
                    layer_cache.keys[:, :, prev_len:, :].clone(),
                    layer_cache.values[:, :, prev_len:, :].clone(),
                )
            )
            layer_cache.keys = layer_cache.keys[:, :, :prev_len, :]
            layer_cache.values = layer_cache.values[:, :, :prev_len, :]

        h = h_cut_in
        kw = dict(cut_kwargs)
        kw["attention_mask"] = add_mask
        for l_idx in range(l_cut, n_layers):
            out_l = lm.layers[l_idx](h, **kw)
            h = out_l[0] if isinstance(out_l, tuple) else out_l

        h_norm = lm.norm(h)
        logits_dehist = lm_head(h_norm[0:1, -1:, :])[0, 0, :].float()
        return logits_dehist
    finally:
        for l_idx, sk, sv in saved_kv:
            layer_cache = past.layers[l_idx]
            layer_cache.keys = torch.cat([layer_cache.keys[:, :, :prev_len, :], sk], dim=2)
            layer_cache.values = torch.cat([layer_cache.values[:, :, :prev_len, :], sv], dim=2)


@torch.inference_mode()
def generate_dual_channel(
    model,
    batch: dict,
    eos_token_id: int | set[int],
    multichar_mask: torch.Tensor | None,
    cfg: DualChannelConfig,
    *,
    max_new_tokens: int = 512,
    merge_size: int | None = None,
    tokenizer=None,
    continuation_tables: tuple[torch.Tensor, torch.Tensor] | None = None,
    struct_vocab: TableStructVocab | None = None,
    task: str = "text",
) -> tuple[list[int], dict[str, int]]:
    """Run unified Depth-Stratified Dual-Channel Debiasing (DS-DCD) on a frozen VLM.

    Returns ``(gen_ids, stats)`` where ``stats`` contains:
    - ``triggers``: total changed steps (``dsha_flips + lex_flips``)
    - ``dsha_checks``: number of steps where DSHA suffix replay actually executed
    - ``dsha_flips``: number of steps flipped by Channel 1 (DSHA)
    - ``lex_flips``: number of steps flipped by Channel 2 (MV-HLC)
    - ``mv_vetoes``: number of lexical flips vetoed by mid-layer visual readout verification
    """
    eos_ids = resolve_eos_ids(model=model, tokenizer=tokenizer, extra_eos=eos_token_id)
    img_tok_id = model.config.image_token_id
    if merge_size is None:
        vcfg = model.config.vision_config
        merge_size = getattr(vcfg, "spatial_merge_size", None) or getattr(vcfg, "merge_size", 2)
    grid = batch["image_grid_thw"][0].tolist()
    gh, gw = int(grid[1] // merge_size), int(grid[2] // merge_size)
    vis_idx = (batch["input_ids"][0] == img_tok_id).nonzero().flatten()

    lm = model.model.language_model
    lm_head = model.get_output_embeddings()
    embed_tok = lm.embed_tokens
    n_layers = len(lm.layers)
    l_cut, vis_layers = resolve_layer_indices(n_layers, cfg)

    captured_prompt: dict[str, torch.Tensor] = {}

    def capture_prompt_hook(mod, args, kwargs):
        captured_prompt["inputs_embeds"] = kwargs["inputs_embeds"]
        captured_prompt["position_ids"] = kwargs["position_ids"]
        raise StopIteration()

    h_prompt = lm.register_forward_pre_hook(capture_prompt_hook, with_kwargs=True)
    try:
        model(**batch, use_cache=False)
    except StopIteration:
        pass
    finally:
        h_prompt.remove()

    emb_sharp = captured_prompt["inputs_embeds"]
    pos_1 = captured_prompt["position_ids"]
    device = emb_sharp.device
    base_attn = batch["attention_mask"].to(device)
    prompt_len = int(emb_sharp.shape[1])

    grid_valid = (len(vis_idx) == gh * gw) and (gh >= 1 and gw >= 1)
    lex_mode = cfg.lex_reference_mode.lower()
    lex_grid_valid = grid_valid and (gw >= 3 if lex_mode in ("horizontal", "horizontal_wide") else True)
    use_lex_ref = bool(cfg.lex_enabled and cfg.alpha_lex != 0.0 and lex_mode != "none" and lex_grid_valid)

    batch_embs = [emb_sharp]
    lex_ref_slot: int | None = None
    if use_lex_ref:
        v_sharp = emb_sharp[0, vis_idx, :]
        v_ref = build_reference_grid(v_sharp, gh, gw, reference_mode=lex_mode, dilation=cfg.lex_dilation)
        emb_nbr = emb_sharp.clone()
        emb_nbr[0, vis_idx, :] = v_ref
        lex_ref_slot = 1
        batch_embs.append(emb_nbr)

    pos_dim = 1 if pos_1.ndim == 3 else 0
    bsz = len(batch_embs)
    if bsz > 1:
        run_emb = torch.cat(batch_embs, dim=0)
        run_pos = torch.cat([pos_1] * bsz, dim=pos_dim)
        run_attn = torch.cat([base_attn] * bsz, dim=0)
    else:
        run_emb = emb_sharp
        run_pos = pos_1
        run_attn = base_attn.clone()

    id_dtype = batch["input_ids"].dtype
    alpha_len_tbl = continuation_tables[0] if continuation_tables is not None else None
    lead_space_tbl = continuation_tables[1] if continuation_tables is not None else None

    # Register lightweight runtime hooks to capture:
    # 1) Input hidden state & kwargs to layer l_cut (for bit-exact DSHA suffix replay)
    # 2) Output hidden states of vis_layers (for free MV-HLC mid-layer verification)
    step_state: dict[str, Any] = {"record": False, "cut_in": None, "cut_kwargs": None, "vis_out": {}}
    runtime_hooks = []

    def make_cut_pre_hook():
        def pre_hook(mod, args, kwargs):
            if step_state["record"]:
                step_state["cut_in"] = args[0]
                step_state["cut_kwargs"] = dict(kwargs)
        return pre_hook

    def make_vis_post_hook(layer_idx: int):
        def post_hook(mod, args, output):
            if step_state["record"]:
                h_out = output[0] if isinstance(output, tuple) else output
                step_state["vis_out"][layer_idx] = h_out[0, -1, :]
        return post_hook

    need_dsha_hook = bool(cfg.dsha_enabled)
    need_mv_hook = bool(use_lex_ref and (cfg.mv_verify_enabled or cfg.mv_score_weight != 0.0))

    stats = {
        "triggers": 0,
        "dsha_checks": 0,
        "dsha_flips": 0,
        "lex_flips": 0,
        "mv_vetoes": 0,
    }

    try:
        if need_dsha_hook:
            runtime_hooks.append(lm.layers[l_cut].register_forward_pre_hook(make_cut_pre_hook(), with_kwargs=True))
        if need_mv_hook:
            for l_idx in vis_layers:
                runtime_hooks.append(lm.layers[l_idx].register_forward_hook(make_vis_post_hook(l_idx)))

        # Prefill step (record mid-layer states for first generated token; DSHA won't fire at t=0 since n_dec=0)
        step_state["record"] = need_mv_hook
        step_state["vis_out"] = {}
        out = lm(inputs_embeds=run_emb, position_ids=run_pos, attention_mask=run_attn, use_cache=True)
        step_state["record"] = False
        past = out.past_key_values
        lg = lm_head(out.last_hidden_state[:, -1:, :])[:, 0, :].float()
        cur_pos_val = (pos_1[:, :, -1:] if pos_1.ndim == 3 else pos_1[:, -1:]) + 1
        prev_cache_len = prompt_len - 1  # Not used at t=0

        layers_ok = all(
            not hasattr(lyr, "activate_past_recording")
            and not hasattr(lyr, "recurrent_state")
            and not hasattr(lyr, "conv_state")
            for lyr in (getattr(past, "layers", None) or ())
        )
        can_rollback = (
            cfg.verify_prefix_split
            and tokenizer is not None
            and hasattr(past, "crop")
            and hasattr(past, "get_seq_length")
            and not hasattr(past, "conv_states")
            and not hasattr(past, "recurrent_states")
            and layers_ok
        )
        can_dsha_cache = (
            cfg.dsha_enabled
            and hasattr(past, "layers")
            and len(past.layers) == n_layers
            and all(getattr(layer, "keys", None) is not None
                    and getattr(layer, "values", None) is not None for layer in past.layers[l_cut:])
        )
        if cfg.dsha_enabled and not can_dsha_cache:
            raise ValueError("DSHA requires per-layer key/value caches for all replayed layers")

        gen_ids: list[int] = []
        recent_text = ""
        rem_word_chars = 0
        last_nl_idx = -1

        # Precompute span-only OTSL mask {<ecel>, <lcel>, <ucel>, <xcel>}, span-continuation set {<lcel>,<ucel>,<xcel>}, and <nl> id
        nl_tok_id: int | None = None
        otsl_span_mask: torch.Tensor | None = None
        span_cont_ids: set[int] = set()
        if tokenizer is not None and struct_vocab is not None:
            vocab_sz = struct_vocab.otsl_mask.shape[0]
            nl_cand = tokenizer.convert_tokens_to_ids("<nl>")
            if isinstance(nl_cand, int) and 0 <= nl_cand < vocab_sz:
                nl_tok_id = nl_cand
            span_m = torch.zeros(vocab_sz, dtype=torch.bool)
            for tag in ("<ecel>", "<lcel>", "<ucel>", "<xcel>"):
                tid = tokenizer.convert_tokens_to_ids(tag)
                if isinstance(tid, int) and 0 <= tid < vocab_sz:
                    span_m[tid] = True
                    if tag != "<ecel>":
                        span_cont_ids.add(tid)
            if bool(span_m.any()):
                otsl_span_mask = span_m

        for step_idx in range(max_new_tokens):
            raw_top1 = int(lg[0].argmax().item())
            lp_s0 = F.log_softmax(lg[0], dim=-1)
            p_top1 = float(lp_s0[raw_top1].exp().item())

            is_struct_tok = (
                struct_vocab is not None
                and struct_vocab.resolve_candidates(raw_top1, recent_text) is not None
            )
            is_span_struct_tok = (
                is_struct_tok
                and (
                    not cfg.dsha_span_only_otsl
                    or otsl_span_mask is None
                    or not bool(struct_vocab.otsl_mask[raw_top1])
                    or bool(otsl_span_mask[raw_top1])
                )
            )
            in_latex_ctrl = cfg.protect_latex_commands and is_latex_control_context(recent_text)
            is_lexical_step = (
                use_lex_ref
                and not is_struct_tok
                and not in_latex_ctrl
                and (multichar_mask is None or bool(multichar_mask[raw_top1]))
            )

            nxt = raw_top1
            chg = False

            # --- CHANNEL 2: Mid-Layer-Verified Horizontal Lexical Contrast (MV-HLC) ---
            if is_lexical_step:
                forbid = None
                if (
                    cfg.block_midword_space
                    and rem_word_chars > 0
                    and alpha_len_tbl is not None
                    and lead_space_tbl is not None
                ):
                    p0 = lp_s0.exp()
                    nospace_dev = ((~lead_space_tbl) & (alpha_len_tbl > 0)).to(p0.device)
                    if bool((p0[nospace_dev] >= cfg.continuation_min_prob).any().item()):
                        forbid = lead_space_tbl

                lg_ref = lg[lex_ref_slot] if lex_ref_slot is not None else None
                cand_nxt, cand_chg = bounded_spatial_contrast_step(
                    lg[0],
                    lg_ref,
                    alpha=cfg.alpha_lex,
                    eps=cfg.eps_lex,
                    multichar_mask=multichar_mask,
                    top_k=cfg.lex_top_k,
                    min_prob=cfg.lex_min_prob,
                    max_gain_clip=cfg.lex_max_gain_clip,
                    forbid_mask=forbid,
                    non_expanding_bpe=cfg.non_expanding_bpe,
                    preserve_leading_space=cfg.preserve_leading_space,
                    alpha_len_table=alpha_len_tbl,
                    leading_space_table=lead_space_tbl,
                )

                # Free Mid-Layer Visual Readout Verification (ONLY evaluated when a flip is proposed!)
                if cand_chg and cand_nxt != raw_top1 and cfg.mv_verify_enabled and step_state["vis_out"]:
                    lp_mid_sum = None
                    for l_idx in vis_layers:
                        hv = step_state["vis_out"].get(l_idx)
                        if hv is None:
                            continue
                        lg_v = lm_head(lm.norm(hv.unsqueeze(0)))[0].float()
                        lp_v = F.log_softmax(lg_v, dim=-1)
                        lp_mid_sum = lp_v if lp_mid_sum is None else (lp_mid_sum + lp_v)
                    if lp_mid_sum is not None:
                        lp_mid = lp_mid_sum / float(len(vis_layers))
                        delta_mid = float((lp_mid[cand_nxt] - lp_mid[raw_top1]).item())
                        if delta_mid < float(cfg.mv_gate_tau):
                            cand_nxt = raw_top1
                            cand_chg = False
                            stats["mv_vetoes"] += 1

                # 1-step speculative canonical-merge collapse check (from HNCD v2)
                if cand_chg and can_rollback and cand_nxt != raw_top1 and cand_nxt not in eos_ids:
                    w1 = tokenizer.decode([raw_top1], skip_special_tokens=False)
                    wa = tokenizer.decode([cand_nxt], skip_special_tokens=False)
                    if wa and w1.startswith(wa) and w1 != wa:
                        prev_len_spec = past.get_seq_length()
                        spec_t = torch.full((bsz, 1), cand_nxt, device=device, dtype=id_dtype)
                        spec_pos = torch.cat([cur_pos_val] * bsz, dim=pos_dim) if bsz > 1 else cur_pos_val
                        spec_attn = F.pad(run_attn, (0, 1), value=1)
                        spec_out = lm(
                            inputs_embeds=embed_tok(spec_t),
                            position_ids=spec_pos,
                            attention_mask=spec_attn,
                            past_key_values=past,
                            use_cache=True,
                        )
                        lg2 = lm_head(spec_out.last_hidden_state[:, -1:, :])[:, 0, :].float()
                        spec_forbid = None
                        if (
                            cfg.block_midword_space
                            and alpha_len_tbl is not None
                            and lead_space_tbl is not None
                        ):
                            p2_0 = F.softmax(lg2[0], dim=-1)
                            ns_dev = ((~lead_space_tbl) & (alpha_len_tbl > 0)).to(p2_0.device)
                            if bool((p2_0[ns_dev] >= cfg.continuation_min_prob).any().item()):
                                spec_forbid = lead_space_tbl
                        nxt2, _ = bounded_spatial_contrast_step(
                            lg2[0],
                            lg2[lex_ref_slot] if lex_ref_slot is not None else None,
                            alpha=cfg.alpha_lex,
                            eps=cfg.eps_lex,
                            multichar_mask=multichar_mask,
                            top_k=cfg.lex_top_k,
                            min_prob=cfg.lex_min_prob,
                            max_gain_clip=cfg.lex_max_gain_clip,
                            forbid_mask=spec_forbid,
                            non_expanding_bpe=cfg.non_expanding_bpe,
                            preserve_leading_space=cfg.preserve_leading_space,
                            alpha_len_table=alpha_len_tbl,
                            leading_space_table=lead_space_tbl,
                        )
                        w2 = tokenizer.decode([nxt2], skip_special_tokens=False)
                        past.crop(prev_len_spec)
                        if (wa + w2).startswith(w1):
                            cand_nxt = raw_top1
                            cand_chg = False

                nxt, chg = cand_nxt, cand_chg
                if chg:
                    stats["lex_flips"] += 1

            # --- CHANNEL 1: Depth-Scoped History Attenuation / Contrast (DSHA) ---
            elif can_dsha_cache and step_idx > 0 and step_state["cut_in"] is not None:
                scope = cfg.dsha_scope.lower()
                in_scope = (
                    scope == "all"
                    or (scope == "non_lexical" and not is_lexical_step and (not is_struct_tok or is_span_struct_tok))
                    or (scope == "struct_and_formula" and (is_span_struct_tok or task == "formula"))
                    or (scope == "struct_only" and is_span_struct_tok)
                )
                # Exact mathematical plausibility short-circuit: if p_top1 > 1 - min_prob, no runner-up exists!
                if in_scope and (1.0 - p_top1 >= float(cfg.dsha_min_prob)):
                    seq_len = int(run_attn.shape[1])
                    eff_window = int(cfg.dsha_window)
                    if cfg.dsha_row_aligned_window and last_nl_idx >= 0:
                        # Keep the entire current table row (from last <nl> onward) intact!
                        cur_row_len = len(gen_ids) - last_nl_idx
                        eff_window = max(eff_window, cur_row_len)
                    # Causal anchor preservation checks BEFORE running suffix replay (saves compute too!)
                    skip_anchor = False
                    if cfg.dsha_protect_layout_anchors and raw_top1 in eos_ids:
                        skip_anchor = True
                    if (
                        not skip_anchor
                        and cfg.dsha_protect_layout_anchors
                        and not is_struct_tok
                        and tokenizer is not None
                    ):
                        if is_layout_anchor_token(tokenizer.decode([raw_top1], skip_special_tokens=False)):
                            skip_anchor = True
                    if (
                        not skip_anchor
                        and cfg.dsha_require_span_repeat
                        and is_struct_tok
                        and raw_top1 in span_cont_ids
                    ):
                        # Causal necessity: distant history Y_{[0 : t-w)} can only induce copying inertia
                        # toward a span-continuation tag {<lcel>,<ucel>,<xcel>} if that tag occurred in Y_{[0 : t-w)}.
                        masked_hist_len = max(0, len(gen_ids) - eff_window)
                        if raw_top1 not in gen_ids[:masked_hist_len]:
                            skip_anchor = True

                    add_mask = (
                        None
                        if skip_anchor
                        else build_dsha_attention_mask(
                            seq_len=seq_len,
                            prompt_len=prompt_len,
                            window=eff_window,
                            device=device,
                            dtype=emb_sharp.dtype,
                            mask_mode=cfg.dsha_mask_mode,
                        )
                    )
                    if add_mask is not None:
                        stats["dsha_checks"] += 1
                        logits_dehist = _replay_suffix_layers_with_mask(
                            lm=lm,
                            lm_head=lm_head,
                            past=past,
                            l_cut=l_cut,
                            h_cut_in=step_state["cut_in"],
                            cut_kwargs=step_state["cut_kwargs"],
                            add_mask=add_mask,
                            prev_len=prev_cache_len,
                        )
                        cand_mask = None
                        if is_struct_tok and struct_vocab is not None:
                            if cfg.dsha_span_only_otsl and otsl_span_mask is not None and bool(struct_vocab.otsl_mask[raw_top1]):
                                cand_mask = otsl_span_mask
                            else:
                                cand_mask = struct_vocab.resolve_candidates(raw_top1, recent_text)
                        cand_nxt, cand_chg = dsha_select_token(
                            lg[0],
                            logits_dehist,
                            beta=cfg.dsha_beta,
                            min_prob=cfg.dsha_min_prob,
                            rel_plausibility=cfg.dsha_rel_plausibility,
                            min_ite=cfg.dsha_min_ite,
                            max_diff_clip=cfg.dsha_max_diff_clip,
                            candidate_mask=cand_mask,
                        )
                        # Guard against EOS/layout-anchor swaps and purely cosmetic LaTeX style drift
                        if cand_chg and cfg.dsha_protect_layout_anchors and cand_nxt in eos_ids:
                            cand_nxt = raw_top1
                            cand_chg = False
                        if cand_chg and not is_struct_tok and tokenizer is not None:
                            s_old = tokenizer.decode([raw_top1], skip_special_tokens=False)
                            s_new = tokenizer.decode([cand_nxt], skip_special_tokens=False)
                            if (cfg.dsha_protect_layout_anchors and is_layout_anchor_token(s_new)) or (
                                cfg.dsha_guard_cosmetic_latex and is_cosmetic_latex_flip(s_old, s_new)
                            ):
                                cand_nxt = raw_top1
                                cand_chg = False
                        nxt, chg = cand_nxt, cand_chg
                        if chg:
                            stats["dsha_flips"] += 1

            if nxt in eos_ids:
                break
            gen_ids.append(nxt)
            if nl_tok_id is not None and nxt == nl_tok_id:
                last_nl_idx = len(gen_ids) - 1
            stats["triggers"] += int(chg)
            if tokenizer is not None:
                piece = tokenizer.decode([nxt], skip_special_tokens=False)
                recent_text = (recent_text + piece)[-32:]

            if cfg.block_midword_space and alpha_len_tbl is not None:
                chosen_len = int(alpha_len_tbl[nxt].item())
                if chosen_len == 0:
                    rem_word_chars = 0
                elif rem_word_chars > 0:
                    rem_word_chars = max(0, rem_word_chars - chosen_len)
                elif chg and nxt != raw_top1:
                    top1_len = int(alpha_len_tbl[raw_top1].item())
                    if top1_len > chosen_len > 0:
                        rem_word_chars = top1_len - chosen_len

            nxt_t = torch.full((bsz, 1), nxt, device=device, dtype=id_dtype)
            nxt_pos = torch.cat([cur_pos_val] * bsz, dim=pos_dim) if bsz > 1 else cur_pos_val
            nxt_emb = embed_tok(nxt_t)
            cur_pos_val = cur_pos_val + 1
            run_attn = F.pad(run_attn, (0, 1), value=1)

            prev_cache_len = past.get_seq_length()
            step_state["cut_in"] = None
            step_state["cut_kwargs"] = None
            step_state["vis_out"] = {}
            step_state["record"] = need_dsha_hook or need_mv_hook
            out = lm(
                inputs_embeds=nxt_emb,
                position_ids=nxt_pos,
                attention_mask=run_attn,
                past_key_values=past,
                use_cache=True,
            )
            step_state["record"] = False
            past = out.past_key_values
            lg = lm_head(out.last_hidden_state[:, -1:, :])[:, 0, :].float()

        return gen_ids, stats
    finally:
        for hk in runtime_hooks:
            hk.remove()

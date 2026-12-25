"""1D Horizontal Neighbor-Contrastive Decoding (HNCD) and unified baselines for OCR VLMs.

Core formulation:
- Given the projected 2D visual token grid ``V`` of shape ``(H_g, W_g, D)`` from a single vision-encoder
  pass, construct a spatial reference ``S(V)`` in feature space (no extra vision-encoder pass),
  by default a 1D horizontal neighbor averaging filter ``[0.5, 0, 0.5]`` along text rows:

      S_h(V)_{r, c} = 0.5 * (V_{r, c-d} + V_{r, c+d})

- Supports controlled single-loop evaluation across reference baselines:
  * ``reference_mode="none"``        : Single-stream greedy decoding (or ``length_penalty > 0`` penalty baseline)
  * ``reference_mode="identical"``   : Batch=2 ``[V, V]`` numerical equivalence control (``alpha=0``)
  * ``reference_mode="horizontal"``  : 1D horizontal neighbor averaging filter
  * ``reference_mode="vertical"``    : 1D vertical neighbor averaging filter ``[0.5, 0, 0.5]^T``
  * ``reference_mode="2d_ring"``     : 2D 8-neighbor averaging filter
  * ``reference_mode="2d_gaussian"`` : 2D 3x3 separable Gaussian filter in feature space
  * ``reference_mode="mean_erased"`` : Global spatial mean pooling replacement
- Optional BPE subword decoding constraints & plausibility filtering (HNCD v2, disabled by default):
  * ``non_expanding_bpe``  : Token character-length upper bound ``1 <= |y| <= |y_1|`` on lexical candidates.
  * ``preserve_leading_space``: Leading-whitespace matching between candidate ``y`` and greedy top-1 ``y_1``.
  * ``block_midword_space``: Mid-word whitespace masking during subword continuation after splitting a word.
  * ``verify_prefix_split``: One-step lookahead verification with KV-cache rollback when ``y`` is a strict
                             string prefix of ``y_1`` and ``dec(y) + dec(y_next)`` reproduces ``dec(y_1)``.
  * ``top_k`` + ``min_prob``: Top-K and minimum-probability plausibility filtering allowing smaller ``eps``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import torch
import torch.nn.functional as F


def resolve_eos_ids(model=None, tokenizer=None, extra_eos: int | Iterable[int] | None = None) -> set[int]:
    """Collect all valid EOS token IDs across model config, generation_config, tokenizer, and caller."""
    eos_ids: set[int] = set()

    def _add(val):
        if val is None:
            return
        if isinstance(val, int):
            if val >= 0:
                eos_ids.add(int(val))
        elif isinstance(val, Iterable):
            for item in val:
                _add(item)

    _add(extra_eos)
    if tokenizer is not None:
        _add(getattr(tokenizer, "eos_token_id", None))
    if model is not None:
        _add(getattr(getattr(model, "config", None), "eos_token_id", None))
        _add(getattr(getattr(model, "generation_config", None), "eos_token_id", None))
    return eos_ids


def horizontal_hollow_neighbors(v_flat: torch.Tensor, gh: int, gw: int, dilation: int = 1) -> torch.Tensor:
    """Compute 1D horizontal hollow-neighbor interpolation S_h(V) = 0.5*(V_{r,c-d} + V_{r,c+d})."""
    if gh <= 0 or gw <= 0 or v_flat.shape[0] != gh * gw:
        raise ValueError(f"Expected v_flat of length {gh * gw}, got {v_flat.shape[0]}")
    d = max(1, int(dilation))
    if gw < 2 * d + 1:
        if gw < 3:
            return v_flat.clone()
        d = 1
    dim = v_flat.shape[-1]
    grid = v_flat.float().view(gh, gw, dim).permute(2, 0, 1).unsqueeze(0)
    kernel = torch.zeros(2 * d + 1, device=grid.device, dtype=torch.float32)
    kernel[0] = 0.5
    kernel[-1] = 0.5
    weight = kernel.view(1, 1, 1, 2 * d + 1).expand(dim, 1, 1, 2 * d + 1)
    smoothed = F.conv2d(F.pad(grid, (d, d, 0, 0), mode="replicate"), weight, groups=dim)
    return smoothed[0].permute(1, 2, 0).reshape(gh * gw, dim).to(v_flat.dtype)


def vertical_hollow_neighbors(v_flat: torch.Tensor, gh: int, gw: int, dilation: int = 1) -> torch.Tensor:
    """Compute 1D vertical hollow-neighbor interpolation S_v(V) = 0.5*(V_{r-d,c} + V_{r+d,c})."""
    if gh <= 0 or gw <= 0 or v_flat.shape[0] != gh * gw:
        raise ValueError(f"Expected v_flat of length {gh * gw}, got {v_flat.shape[0]}")
    d = max(1, int(dilation))
    if gh < 2 * d + 1:
        if gh < 3:
            return v_flat.clone()
        d = 1
    dim = v_flat.shape[-1]
    grid = v_flat.float().view(gh, gw, dim).permute(2, 0, 1).unsqueeze(0)
    kernel = torch.zeros(2 * d + 1, device=grid.device, dtype=torch.float32)
    kernel[0] = 0.5
    kernel[-1] = 0.5
    weight = kernel.view(1, 1, 2 * d + 1, 1).expand(dim, 1, 2 * d + 1, 1)
    smoothed = F.conv2d(F.pad(grid, (0, 0, d, d), mode="replicate"), weight, groups=dim)
    return smoothed[0].permute(1, 2, 0).reshape(gh * gw, dim).to(v_flat.dtype)


def ring2d_hollow_neighbors(v_flat: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
    """Compute 2D 3x3 8-neighbor hollow ring average (matched 2D isotropic hollow control)."""
    if gh <= 0 or gw <= 0 or v_flat.shape[0] != gh * gw:
        raise ValueError(f"Expected v_flat of length {gh * gw}, got {v_flat.shape[0]}")
    if gh < 2 and gw < 2:
        return v_flat.clone()
    dim = v_flat.shape[-1]
    grid = v_flat.float().view(gh, gw, dim).permute(2, 0, 1).unsqueeze(0)
    kernel = torch.tensor(
        [[1.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0]],
        device=grid.device,
        dtype=torch.float32,
    ) / 8.0
    weight = kernel.view(1, 1, 3, 3).expand(dim, 1, 3, 3)
    smoothed = F.conv2d(F.pad(grid, (1, 1, 1, 1), mode="replicate"), weight, groups=dim)
    return smoothed[0].permute(1, 2, 0).reshape(gh * gw, dim).to(v_flat.dtype)


def gaussian2d_neighbors(v_flat: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
    """Compute 2D 3x3 separable Gaussian blur in visual feature space."""
    if gh <= 0 or gw <= 0 or v_flat.shape[0] != gh * gw:
        raise ValueError(f"Expected v_flat of length {gh * gw}, got {v_flat.shape[0]}")
    dim = v_flat.shape[-1]
    grid = v_flat.float().view(gh, gw, dim).permute(2, 0, 1).unsqueeze(0)
    k1 = torch.tensor([0.25, 0.5, 0.25], device=grid.device, dtype=torch.float32)
    k2 = torch.outer(k1, k1)
    weight = k2.view(1, 1, 3, 3).expand(dim, 1, 3, 3)
    smoothed = F.conv2d(F.pad(grid, (1, 1, 1, 1), mode="replicate"), weight, groups=dim)
    return smoothed[0].permute(1, 2, 0).reshape(gh * gw, dim).to(v_flat.dtype)


def mean_erased_neighbors(v_flat: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
    """Replace every visual token with the image's global spatial mean (content-erased control)."""
    if gh <= 0 or gw <= 0 or v_flat.shape[0] != gh * gw:
        raise ValueError(f"Expected v_flat of length {gh * gw}, got {v_flat.shape[0]}")
    mean_tok = v_flat.float().mean(dim=0, keepdim=True).expand_as(v_flat)
    return mean_tok.to(v_flat.dtype)


def build_reference_grid(
    v_flat: torch.Tensor,
    gh: int,
    gw: int,
    reference_mode: str = "horizontal",
    dilation: int = 1,
) -> torch.Tensor:
    """Construct the reference visual token grid for spatial/visual contrastive decoding."""
    mode = reference_mode.lower()
    if mode == "horizontal":
        return horizontal_hollow_neighbors(v_flat, gh, gw, dilation=dilation)
    if mode == "horizontal_wide":
        return horizontal_hollow_neighbors(v_flat, gh, gw, dilation=max(2, dilation))
    if mode == "vertical":
        return vertical_hollow_neighbors(v_flat, gh, gw, dilation=dilation)
    if mode == "2d_ring":
        return ring2d_hollow_neighbors(v_flat, gh, gw)
    if mode == "2d_gaussian":
        return gaussian2d_neighbors(v_flat, gh, gw)
    if mode == "mean_erased":
        return mean_erased_neighbors(v_flat, gh, gw)
    if mode == "identical":
        return v_flat.clone()
    raise ValueError(f"Unsupported reference_mode: {reference_mode!r}")


def visual_high_freq_ratio(v_sharp: torch.Tensor, v_ref: torch.Tensor) -> float:
    """Relative Frobenius energy ||V - S(V)|| / (||V|| + 1e-6) measuring feature perturbation norm."""
    diff_norm = torch.linalg.vector_norm((v_sharp.float() - v_ref.float()).reshape(-1))
    base_norm = torch.linalg.vector_norm(v_sharp.float().reshape(-1))
    return float((diff_norm / (base_norm + 1e-6)).item())


def build_multichar_mask(tokenizer, vocab_size: int, max_regular_id: int | None = None) -> torch.Tensor:
    """Return a CPU boolean tensor marking regular multi-character lexical tokens.

    Excludes special tokens, LaTeX/HTML/OTSL markup tokens containing ``\\ < > { } [ ]``,
    and tokens with fewer than 2 Unicode letter/ideograph characters (``ch.isalpha()``).
    """
    special = set(getattr(tokenizer, "all_special_ids", ()) or ())
    markup_chars = set("\\<>{}[]")
    mask = torch.zeros(vocab_size, dtype=torch.bool)
    for _, idx in tokenizer.get_vocab().items():
        if idx >= vocab_size or idx in special:
            continue
        if max_regular_id is not None and idx >= max_regular_id:
            continue
        dec = tokenizer.decode([idx], skip_special_tokens=False)
        st = dec.lstrip(" ")
        if "\ufffd" in dec or any(ch in markup_chars for ch in st):
            continue
        if sum(ch.isalpha() for ch in st) >= 2:
            mask[idx] = True
    return mask


def build_subword_continuation_tables(
    tokenizer,
    vocab_size: int,
    max_regular_id: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build ``(alpha_len, leading_space_alpha)`` CPU tensors for BPE horizon & continuation constraints.

    - ``alpha_len[i]``: count of alphabetic/ideograph chars in pure lexical token ``i`` (0 for non-lexical,
      special, markup, whitespace-containing, or digit/punctuation-mixed tokens).
    - ``leading_space_alpha[i]``: True iff lexical token ``i`` starts with ASCII space ``' '`` and
      has ``alpha_len[i] > 0`` (e.g. BPE word-initial ``' mber'``).
    """
    special = set(getattr(tokenizer, "all_special_ids", ()) or ())
    markup_chars = set("\\<>{}[]")
    alpha_len = torch.zeros(vocab_size, dtype=torch.int16)
    leading_space_alpha = torch.zeros(vocab_size, dtype=torch.bool)
    for _, idx in tokenizer.get_vocab().items():
        if idx >= vocab_size or idx in special:
            continue
        if max_regular_id is not None and idx >= max_regular_id:
            continue
        dec = tokenizer.decode([idx], skip_special_tokens=False)
        if "\ufffd" in dec or not dec:
            continue
        st = dec.lstrip(" ")
        if not st or any(ch in markup_chars for ch in st):
            continue
        if any(ch in " \t\r\n" for ch in st):
            continue
        # Require every stripped character to be alphabetic/ideograph (pure lexical token)
        if not all(ch.isalpha() for ch in st):
            continue
        alpha_len[idx] = min(len(st), 32767)
        if dec[0] == " ":
            leading_space_alpha[idx] = True
    return alpha_len, leading_space_alpha


@dataclass
class TableStructVocab:
    """Format-agnostic local table-topology token masks for OTSL and HTML OCR-VLMs.

    Covers local binary/multi-way boundary decisions directly governed by 1-patch horizontal
    and vertical visual features (excluding global multi-row integer span counters):
    - ``otsl_mask``: atomic OTSL structural tags (``<fcel>``, ``<ecel>``, ``<lcel>``,
      ``<ucel>``, ``<xcel>``, ``<nl>``).
    - ``html_td_attr_mask``: HTML cell-opening topology branch tokens immediately after
      ``<td`` / ``<th`` (``>`` vs `` colspan`` vs `` rowspan``).
    """

    otsl_mask: torch.Tensor
    html_td_attr_mask: torch.Tensor

    def resolve_candidates(self, top1_id: int, recent_text: str) -> torch.Tensor | None:
        """Return valid structural candidate mask if ``top1_id`` is a local table-topology decision."""
        if top1_id < 0 or top1_id >= self.otsl_mask.shape[0]:
            return None
        if bool(self.otsl_mask[top1_id]):
            return self.otsl_mask
        if bool(self.html_td_attr_mask[top1_id]):
            tail = recent_text[-8:]
            if (tail.endswith("<td") or tail.endswith("<th") or tail.endswith("><td") or tail.endswith("><th")) and not (
                tail.endswith("</td") or tail.endswith("</th")
            ):
                return self.html_td_attr_mask
        return None


def build_table_struct_vocab(tokenizer, vocab_size: int) -> TableStructVocab:
    """Discover OTSL and HTML local table-topology token IDs directly from the model's tokenizer."""
    otsl_tags = {"<fcel>", "<ecel>", "<lcel>", "<ucel>", "<xcel>", "<nl>"}
    html_td_branches = {">", " colspan", " rowspan", ' colspan="', ' rowspan="'}

    otsl_mask = torch.zeros(vocab_size, dtype=torch.bool)
    html_td_attr_mask = torch.zeros(vocab_size, dtype=torch.bool)

    for _, idx in tokenizer.get_vocab().items():
        if idx < 0 or idx >= vocab_size:
            continue
        dec = tokenizer.decode([idx], skip_special_tokens=False)
        if dec in otsl_tags:
            otsl_mask[idx] = True
        if dec in html_td_branches:
            html_td_attr_mask[idx] = True

    return TableStructVocab(
        otsl_mask=otsl_mask,
        html_td_attr_mask=html_td_attr_mask,
    )


def bounded_structural_contrast_step(
    logits_sharp: torch.Tensor,
    logits_ref_a: torch.Tensor | None,
    logits_ref_b: torch.Tensor | None,
    struct_cand_mask: torch.Tensor,
    *,
    struct_mode: str = "max",
    alpha_struct: float = 2.0,
    eps_struct: float = 1e-2,
    min_prob_struct: float = 5e-3,
    rel_plausibility_struct: float = 0.0,
    max_gain_clip: float | None = 5.0,
) -> tuple[int, bool]:
    """Select next table-topology token via orthogonal axial spatial contrast.

    Under ``struct_mode="max"`` (OACD), ``logits_ref_a`` is the 1D horizontal hollow branch
    ``S_h(V)`` and ``logits_ref_b`` is the 1D vertical hollow branch ``S_v(V)``, yielding:

        g_perp(y) = max(g_h(y), g_v(y)) = log((p_s(y) + eps) / (min(p_h(y), p_v(y)) + eps))

    A structural boundary token is reinforced whenever destroying *either* its horizontal
    or vertical local neighborhood collapses its probability, while template hallucinations
    that survive both 1D projections receive near-zero or negative gain.
    """
    lp_s = F.log_softmax(logits_sharp.float(), dim=-1)
    top1_s = int(lp_s.argmax().item())
    mode = struct_mode.lower()

    if alpha_struct == 0.0 or mode == "none":
        return top1_s, False

    p_s = lp_s.exp()

    def _gain(logits_ref: torch.Tensor) -> torch.Tensor:
        p_d = F.softmax(logits_ref.float(), dim=-1)
        g = torch.log(p_s + eps_struct) - torch.log(p_d + eps_struct)
        if max_gain_clip is not None and max_gain_clip > 0.0:
            g = g.clamp(min=-float(max_gain_clip), max=float(max_gain_clip))
        return g

    if mode == "max":
        if logits_ref_a is None or logits_ref_b is None:
            return top1_s, False
        gain = torch.maximum(_gain(logits_ref_a), _gain(logits_ref_b))
    elif mode == "mean":
        if logits_ref_a is None or logits_ref_b is None:
            return top1_s, False
        gain = 0.5 * (_gain(logits_ref_a) + _gain(logits_ref_b))
    elif mode in ("horizontal", "vertical", "2d_ring"):
        ref = logits_ref_a if mode == "horizontal" else logits_ref_b
        if ref is None:
            return top1_s, False
        gain = _gain(ref)
    else:
        raise ValueError(f"Unsupported struct_mode: {struct_mode!r}")

    score = lp_s + float(alpha_struct) * gain
    valid = struct_cand_mask.to(score.device)
    if min_prob_struct > 0.0:
        valid = valid & (p_s >= float(min_prob_struct))
    if rel_plausibility_struct > 0.0:
        valid = valid & (p_s >= float(rel_plausibility_struct) * p_s[top1_s])
    valid = valid.clone()
    valid[top1_s] = True
    score = score.masked_fill(~valid, float("-inf"))

    nxt = int(score.argmax().item())
    return nxt, (nxt != top1_s)


def bounded_spatial_contrast_step(
    logits_sharp: torch.Tensor,
    logits_neighbor: torch.Tensor | None,
    alpha: float = 2.0,
    eps: float = 1e-3,
    multichar_mask: torch.Tensor | None = None,
    *,
    top_k: int = 0,
    min_prob: float = 0.0,
    max_top1_gain: float | None = None,
    max_gain_clip: float | None = None,
    length_penalty: float = 0.0,
    forbid_mask: torch.Tensor | None = None,
    non_expanding_bpe: bool = False,
    preserve_leading_space: bool = False,
    alpha_len_table: torch.Tensor | None = None,
    leading_space_table: torch.Tensor | None = None,
) -> tuple[int, bool]:
    """Select next token using bounded spatial visual contrast (or controlled length-penalty baseline).

    Returns ``(next_token_id, changed_from_unconstrained_greedy)``.
    At ``alpha == 0.0`` and ``length_penalty == 0.0`` (with ``forbid_mask is None``), always returns
    exact greedy argmax of ``logits_sharp``.
    """
    raw_lp_s = F.log_softmax(logits_sharp.float(), dim=-1)
    unconstrained_top1 = int(raw_lp_s.argmax().item())

    if forbid_mask is not None:
        fm = forbid_mask.to(raw_lp_s.device)
        masked_logits = logits_sharp.float().masked_fill(fm, float("-inf"))
        lp_s = F.log_softmax(masked_logits, dim=-1)
    else:
        lp_s = raw_lp_s
    top1_s = int(lp_s.argmax().item())

    # Subword length-penalty baseline (single-stream, Reviewer 1 control)
    if length_penalty > 0.0 and alpha == 0.0:
        if multichar_mask is not None and not bool(multichar_mask[top1_s]):
            return top1_s, (top1_s != unconstrained_top1)
        score = lp_s.clone()
        if multichar_mask is not None:
            mc = multichar_mask.to(lp_s.device)
            score = score - float(length_penalty) * mc.float()
        nxt = int(score.argmax().item())
        return nxt, (nxt != unconstrained_top1)

    if alpha == 0.0 or logits_neighbor is None:
        return top1_s, (top1_s != unconstrained_top1)

    if multichar_mask is not None and not bool(multichar_mask[top1_s]):
        return top1_s, (top1_s != unconstrained_top1)

    if forbid_mask is not None:
        fm = forbid_mask.to(logits_neighbor.device)
        lp_d = F.log_softmax(logits_neighbor.float().masked_fill(fm, float("-inf")), dim=-1)
    else:
        lp_d = F.log_softmax(logits_neighbor.float(), dim=-1)

    if max_top1_gain is not None:
        top1_visual_gain = float((lp_s[top1_s] - lp_d[top1_s]).item())
        if top1_visual_gain > float(max_top1_gain):
            return top1_s, (top1_s != unconstrained_top1)

    p_s = lp_s.exp()
    p_d = lp_d.exp()
    gain = torch.log(p_s + eps) - torch.log(p_d + eps)
    if max_gain_clip is not None and max_gain_clip > 0.0:
        gain = gain.clamp(min=-float(max_gain_clip), max=float(max_gain_clip))

    score = lp_s + alpha * gain

    need_filter = (
        top_k > 0
        or min_prob > 0.0
        or (non_expanding_bpe and alpha_len_table is not None)
        or (preserve_leading_space and leading_space_table is not None)
    )
    if need_filter:
        valid = torch.ones_like(score, dtype=torch.bool)
        if min_prob > 0.0:
            valid = valid & (p_s >= float(min_prob))
        if top_k > 0 and top_k < score.shape[-1]:
            kth_vals = torch.topk(lp_s, k=int(top_k)).values
            valid = valid & (lp_s >= kth_vals[-1])
        if non_expanding_bpe and alpha_len_table is not None:
            alen = alpha_len_table.to(score.device)
            top1_len = int(alen[top1_s].item())
            if top1_len > 0:
                valid = valid & (alen >= 1) & (alen <= top1_len)
        if preserve_leading_space and leading_space_table is not None:
            lspace = leading_space_table.to(score.device)
            want_space = bool(lspace[top1_s].item())
            valid = valid & (lspace == want_space)
        valid[top1_s] = True
        score = score.masked_fill(~valid, float("-inf"))

    nxt = int(score.argmax().item())
    return nxt, (nxt != unconstrained_top1)


@torch.inference_mode()
def generate_hncd(
    model,
    batch: dict,
    eos_token_id: int | set[int],
    multichar_mask: torch.Tensor | None,
    alpha: float = 2.0,
    eps: float = 1e-3,
    max_new_tokens: int = 512,
    merge_size: int | None = None,
    *,
    tokenizer=None,
    reference_mode: str = "horizontal",
    dilation: int = 1,
    top_k: int = 0,
    min_prob: float = 0.0,
    max_top1_gain: float | None = None,
    max_gain_clip: float | None = None,
    sharpness_ref: float = 0.0,
    length_penalty: float = 0.0,
    non_expanding_bpe: bool = False,
    preserve_leading_space: bool = False,
    block_midword_space: bool = False,
    verify_prefix_split: bool = False,
    continuation_tables: tuple[torch.Tensor, torch.Tensor] | None = None,
    continuation_min_prob: float = 5e-3,
    struct_vocab: TableStructVocab | None = None,
    struct_mode: str = "none",
    alpha_struct: float = 0.0,
    eps_struct: float = 1e-2,
    min_prob_struct: float = 5e-3,
    rel_plausibility_struct: float = 0.0,
) -> tuple[list[int], int]:
    """Run unified single-loop decoding on any native Transformers VLM exposing
    ``model.model.language_model`` and 2D ``image_grid_thw``.
    """
    eos_ids = resolve_eos_ids(model=model, tokenizer=tokenizer, extra_eos=eos_token_id)
    img_tok_id = model.config.image_token_id
    if merge_size is None:
        vcfg = model.config.vision_config
        merge_size = getattr(vcfg, "spatial_merge_size", None) or getattr(vcfg, "merge_size", 2)
    grid = batch["image_grid_thw"][0].tolist()
    gh, gw = int(grid[1] // merge_size), int(grid[2] // merge_size)
    vis_idx = (batch["input_ids"][0] == img_tok_id).nonzero().flatten()

    captured = {}

    def capture_pre_hook(mod, args, kwargs):
        captured["inputs_embeds"] = kwargs["inputs_embeds"]
        captured["position_ids"] = kwargs["position_ids"]
        raise StopIteration()

    lm = model.model.language_model
    handle = lm.register_forward_pre_hook(capture_pre_hook, with_kwargs=True)
    try:
        model(**batch, use_cache=False)
    except StopIteration:
        pass
    finally:
        handle.remove()

    emb_sharp = captured["inputs_embeds"]
    pos_1 = captured["position_ids"]
    device = emb_sharp.device
    base_attn = batch["attention_mask"].to(device)

    mode = reference_mode.lower()
    smode = struct_mode.lower()
    grid_valid = (len(vis_idx) == gh * gw) and (gh >= 1 and gw >= 1)
    lex_grid_valid = grid_valid
    if mode in ("horizontal", "horizontal_wide") and gw < 3:
        lex_grid_valid = False
    if mode == "vertical" and gh < 3:
        lex_grid_valid = False

    alpha_eff = float(alpha)
    use_lex_ref = (mode != "none") and lex_grid_valid and (alpha_eff != 0.0 or mode == "identical")

    use_struct = (
        smode != "none"
        and float(alpha_struct) > 0.0
        and struct_vocab is not None
        and grid_valid
        and (gw >= 3 if smode in ("horizontal", "max", "mean") else True)
        and (gh >= 3 if smode in ("vertical", "max", "mean") else True)
    )

    v_sharp = emb_sharp[0, vis_idx, :] if (use_lex_ref or use_struct) else None
    batch_embs = [emb_sharp]
    lex_ref_slot: int | None = None
    struct_h_slot: int | None = None
    struct_v_slot: int | None = None

    if use_lex_ref and v_sharp is not None:
        v_ref = build_reference_grid(v_sharp, gh, gw, reference_mode=mode, dilation=dilation)
        if sharpness_ref > 0.0 and alpha_eff > 0.0 and mode != "identical":
            hf_ratio = visual_high_freq_ratio(v_sharp, v_ref)
            scale = min(1.0, (hf_ratio / float(sharpness_ref)) ** 2)
            alpha_eff = alpha_eff * scale
            if alpha_eff < 0.05:
                alpha_eff = 0.0
                use_lex_ref = False
        if use_lex_ref:
            emb_nbr = emb_sharp.clone()
            emb_nbr[0, vis_idx, :] = v_ref
            lex_ref_slot = len(batch_embs)
            batch_embs.append(emb_nbr)
            if mode == "horizontal" and dilation == 1:
                struct_h_slot = lex_ref_slot

    if use_struct and v_sharp is not None:
        if smode in ("horizontal", "max", "mean") and struct_h_slot is None:
            v_h = build_reference_grid(v_sharp, gh, gw, reference_mode="horizontal", dilation=1)
            emb_h = emb_sharp.clone()
            emb_h[0, vis_idx, :] = v_h
            struct_h_slot = len(batch_embs)
            batch_embs.append(emb_h)
        if smode in ("vertical", "max", "mean", "2d_ring"):
            ref_kind = "2d_ring" if smode == "2d_ring" else "vertical"
            v_b = build_reference_grid(v_sharp, gh, gw, reference_mode=ref_kind, dilation=1)
            emb_b = emb_sharp.clone()
            emb_b[0, vis_idx, :] = v_b
            struct_v_slot = len(batch_embs)
            batch_embs.append(emb_b)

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

    lm_head = model.get_output_embeddings()
    embed_tok = lm.embed_tokens
    id_dtype = batch["input_ids"].dtype

    out = lm(inputs_embeds=run_emb, position_ids=run_pos, attention_mask=run_attn, use_cache=True)
    past = out.past_key_values
    lg = lm_head(out.last_hidden_state[:, -1:, :])[:, 0, :].float()
    cur_pos_val = (pos_1[:, :, -1:] if pos_1.ndim == 3 else pos_1[:, -1:]) + 1

    alpha_len_tbl = None
    lead_space_tbl = None
    if continuation_tables is not None:
        alpha_len_tbl, lead_space_tbl = continuation_tables

    layers_ok = all(
        not hasattr(lyr, "activate_past_recording")
        and not hasattr(lyr, "recurrent_state")
        and not hasattr(lyr, "conv_state")
        for lyr in (getattr(past, "layers", None) or ())
    )
    can_rollback = (
        verify_prefix_split
        and tokenizer is not None
        and hasattr(past, "crop")
        and hasattr(past, "get_seq_length")
        and not hasattr(past, "conv_states")
        and not hasattr(past, "recurrent_states")
        and layers_ok
    )

    gen_ids: list[int] = []
    recent_text = ""
    n_changed = 0
    rem_word_chars = 0

    for _ in range(max_new_tokens):
        raw_top1 = int(lg[0].argmax().item())
        struct_cands = (
            struct_vocab.resolve_candidates(raw_top1, recent_text)
            if (use_struct and struct_vocab is not None)
            else None
        )

        if struct_cands is not None:
            nxt, chg = bounded_structural_contrast_step(
                lg[0],
                lg[struct_h_slot] if struct_h_slot is not None else None,
                lg[struct_v_slot] if struct_v_slot is not None else None,
                struct_cands,
                struct_mode=smode,
                alpha_struct=float(alpha_struct),
                eps_struct=float(eps_struct),
                min_prob_struct=float(min_prob_struct),
                rel_plausibility_struct=float(rel_plausibility_struct),
                max_gain_clip=max_gain_clip,
            )
        else:
            forbid = None
            if block_midword_space and rem_word_chars > 0 and alpha_len_tbl is not None and lead_space_tbl is not None:
                p0 = F.softmax(lg[0], dim=-1)
                nospace_alpha = (~lead_space_tbl) & (alpha_len_tbl > 0)
                nospace_dev = nospace_alpha.to(p0.device)
                if bool((p0[nospace_dev] >= continuation_min_prob).any().item()):
                    forbid = lead_space_tbl

            lg_ref = lg[lex_ref_slot] if lex_ref_slot is not None else None
            nxt, chg = bounded_spatial_contrast_step(
                lg[0],
                lg_ref,
                alpha=alpha_eff,
                eps=eps,
                multichar_mask=multichar_mask,
                top_k=top_k,
                min_prob=min_prob,
                max_top1_gain=max_top1_gain,
                max_gain_clip=max_gain_clip,
                length_penalty=length_penalty if lex_ref_slot is None else 0.0,
                forbid_mask=forbid,
                non_expanding_bpe=non_expanding_bpe,
                preserve_leading_space=preserve_leading_space,
                alpha_len_table=alpha_len_tbl,
                leading_space_table=lead_space_tbl,
            )

            # 1-step speculative canonical-merge collapse check when splitting a BPE token into its own prefix
            if chg and can_rollback and nxt != raw_top1 and nxt not in eos_ids:
                w1 = tokenizer.decode([raw_top1], skip_special_tokens=False)
                wa = tokenizer.decode([nxt], skip_special_tokens=False)
                if wa and w1.startswith(wa) and w1 != wa:
                    prev_len = past.get_seq_length()
                    spec_t = torch.full((bsz, 1), nxt, device=device, dtype=id_dtype)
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
                    if block_midword_space and alpha_len_tbl is not None and lead_space_tbl is not None:
                        p2_0 = F.softmax(lg2[0], dim=-1)
                        ns_dev = ((~lead_space_tbl) & (alpha_len_tbl > 0)).to(p2_0.device)
                        if bool((p2_0[ns_dev] >= continuation_min_prob).any().item()):
                            spec_forbid = lead_space_tbl
                    nxt2, _ = bounded_spatial_contrast_step(
                        lg2[0],
                        lg2[lex_ref_slot] if lex_ref_slot is not None else None,
                        alpha=alpha_eff,
                        eps=eps,
                        multichar_mask=multichar_mask,
                        top_k=top_k,
                        min_prob=min_prob,
                        max_top1_gain=max_top1_gain,
                        max_gain_clip=max_gain_clip,
                        length_penalty=length_penalty if lex_ref_slot is None else 0.0,
                        forbid_mask=spec_forbid,
                        non_expanding_bpe=non_expanding_bpe,
                        preserve_leading_space=preserve_leading_space,
                        alpha_len_table=alpha_len_tbl,
                        leading_space_table=lead_space_tbl,
                    )
                    w2 = tokenizer.decode([nxt2], skip_special_tokens=False)
                    past.crop(prev_len)
                    if (wa + w2).startswith(w1):
                        # Split merely reproduced w1 character-for-character -> keep canonical BPE token raw_top1
                        nxt = raw_top1
                        chg = False

        if nxt in eos_ids:
            break
        gen_ids.append(nxt)
        n_changed += int(chg)
        if use_struct and tokenizer is not None:
            piece = tokenizer.decode([nxt], skip_special_tokens=False)
            recent_text = (recent_text + piece)[-32:]

        if block_midword_space and alpha_len_tbl is not None:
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

        out = lm(
            inputs_embeds=nxt_emb,
            position_ids=nxt_pos,
            attention_mask=run_attn,
            past_key_values=past,
            use_cache=True,
        )
        past = out.past_key_values
        lg = lm_head(out.last_hidden_state[:, -1:, :])[:, 0, :].float()

    return gen_ids, n_changed


# Backward-compatible alias
generate_paddle_hncd = generate_hncd

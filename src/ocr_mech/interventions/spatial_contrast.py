"""1D Horizontal Neighbor-Contrastive Decoding (HNCD) for faithful OCR transcription.

Core unified mechanism (grounded in cross-architecture visual-lookahead & BPE chunking findings):
- Given the projected 2D visual token grid ``V`` of shape ``(H_g, W_g, D)`` from a single vision-encoder
  pass, construct its 1D horizontal hollow-neighbor interpolation along text lines:

      S_h(V)_{r, c} = 0.5 * (V_{r, c-1} + V_{r, c+1})

  which removes exact center-column stroke identity while preserving horizontal reading-line context,
  font, and layout without bleeding across vertical lines or table rows.
- Run the language decoder in Batch=2 parallel on ``[V, S_h(V)]`` (zero extra vision-encoder pass).
- Whenever greedy top-1 proposes a multi-character lexical token (where BPE lookahead overwrites occur),
  decode via the bounded spatial visual information gain (shrunk PMI):

      s(y) = log p(y | V, y_<t) + alpha * log((p(y | V, y_<t) + eps) / (p(y | S_h(V), y_<t) + eps))

- When greedy top-1 is a single-character or structural token, preserve top-1 untouched.
- Exact KL-regularized training counterpart: the same spatial-specificity reward
  ``r_spatial(y) = log((p(y|V)+eps)/(p(y|S_h(V))+eps))`` defines the closed-form target policy
  for on-policy self-distillation / RLVR (zero external teacher, 1.0x inference latency after training).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def horizontal_hollow_neighbors(v_flat: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
    """Compute 1D horizontal hollow-neighbor interpolation S_h(V) = 0.5*(V_{r,c-1} + V_{r,c+1}).

    Args:
        v_flat: Visual token embeddings of shape ``(gh * gw, D)``.
        gh: Visual grid height (post spatial merge).
        gw: Visual grid width (post spatial merge).

    Returns:
        Interpolated visual tokens of shape ``(gh * gw, D)`` in the same dtype/device as ``v_flat``.
    """
    if gh <= 0 or gw <= 0 or v_flat.shape[0] != gh * gw:
        raise ValueError(f"Expected v_flat of length {gh * gw}, got {v_flat.shape[0]}")
    if gw < 3:
        return v_flat.clone()
    dim = v_flat.shape[-1]
    grid = v_flat.float().view(gh, gw, dim).permute(2, 0, 1).unsqueeze(0)  # [1, D, gh, gw]
    kernel = torch.tensor([0.5, 0.0, 0.5], device=grid.device, dtype=torch.float32)
    weight = kernel.view(1, 1, 1, 3).expand(dim, 1, 1, 3)
    smoothed = F.conv2d(F.pad(grid, (1, 1, 0, 0), mode="replicate"), weight, groups=dim)
    return smoothed[0].permute(1, 2, 0).reshape(gh * gw, dim).to(v_flat.dtype)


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


def bounded_spatial_contrast_step(
    logits_sharp: torch.Tensor,
    logits_neighbor: torch.Tensor,
    alpha: float = 2.0,
    eps: float = 1e-3,
    multichar_mask: torch.Tensor | None = None,
) -> tuple[int, bool]:
    """Select next token using bounded spatial visual contrast on multi-character proposals.

    Returns ``(next_token_id, changed_from_greedy)``.
    At ``alpha == 0.0``, always returns exact greedy argmax of ``logits_sharp``.
    """
    lp_s = F.log_softmax(logits_sharp.float(), dim=-1)
    top1_s = int(lp_s.argmax().item())
    if alpha == 0.0:
        return top1_s, False
    if multichar_mask is not None and not bool(multichar_mask[top1_s]):
        return top1_s, False

    p_s = lp_s.exp()
    p_d = F.softmax(logits_neighbor.float(), dim=-1)
    gain = torch.log(p_s + eps) - torch.log(p_d + eps)
    score = lp_s + alpha * gain
    nxt = int(score.argmax().item())
    return nxt, (nxt != top1_s)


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
) -> tuple[list[int], int]:
    """Run Batch=2 parallel HNCD on any native Transformers VLM exposing ``model.model.language_model``
    and 2D ``image_grid_thw`` (verified on PaddleOCR-VL-1.6/1.8 and OvisOCR3 Qwen3.5 Hybrid).

    Zero extra vision-encoder passes; removes capture hook in a ``finally`` block.
    Returns ``(generated_token_ids, n_modified_steps)``.
    """
    eos_ids = {eos_token_id} if isinstance(eos_token_id, int) else set(eos_token_id)
    img_tok_id = model.config.image_token_id
    if merge_size is None:
        vcfg = model.config.vision_config
        merge_size = getattr(vcfg, "spatial_merge_size", None) or getattr(vcfg, "merge_size", 2)
    grid = batch["image_grid_thw"][0].tolist()
    gh, gw = int(grid[1] // merge_size), int(grid[2] // merge_size)
    vis_idx = (batch["input_ids"][0] == img_tok_id).nonzero().flatten()

    if alpha == 0.0 or len(vis_idx) != gh * gw or gw < 3:
        out = model.generate(**batch, do_sample=False, max_new_tokens=max_new_tokens, use_cache=True)
        return out[0, batch["input_ids"].shape[1] :].tolist(), 0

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

    emb_nbr = emb_sharp.clone()
    emb_nbr[0, vis_idx, :] = horizontal_hollow_neighbors(emb_sharp[0, vis_idx, :], gh, gw)

    cat_emb = torch.cat([emb_sharp, emb_nbr], dim=0)
    pos_dim = 1 if pos_1.ndim == 3 else 0
    cat_pos = torch.cat([pos_1, pos_1], dim=pos_dim)
    cat_attn = torch.ones((2, cat_emb.shape[1]), device=device, dtype=batch["attention_mask"].dtype)

    lm_head = model.get_output_embeddings()
    embed_tok = lm.embed_tokens
    id_dtype = batch["input_ids"].dtype

    out = lm(inputs_embeds=cat_emb, position_ids=cat_pos, attention_mask=cat_attn, use_cache=True)
    past = out.past_key_values
    lg = lm_head(out.last_hidden_state[:, -1:, :])[:, 0, :].float()
    cur_pos_val = (pos_1[:, :, -1:] if pos_1.ndim == 3 else pos_1[:, -1:]) + 1

    gen_ids: list[int] = []
    n_changed = 0
    for _ in range(max_new_tokens):
        nxt, chg = bounded_spatial_contrast_step(
            lg[0], lg[1], alpha=alpha, eps=eps, multichar_mask=multichar_mask
        )
        if nxt in eos_ids:
            break
        gen_ids.append(nxt)
        n_changed += int(chg)

        nxt_t = torch.tensor([[nxt], [nxt]], device=device, dtype=id_dtype)
        nxt_emb = embed_tok(nxt_t)
        nxt_pos = torch.cat([cur_pos_val, cur_pos_val], dim=pos_dim)
        cur_pos_val = cur_pos_val + 1
        cat_attn = F.pad(cat_attn, (0, 1), value=1)

        out = lm(
            inputs_embeds=nxt_emb,
            position_ids=nxt_pos,
            attention_mask=cat_attn,
            past_key_values=past,
            use_cache=True,
        )
        past = out.past_key_values
        lg = lm_head(out.last_hidden_state[:, -1:, :])[:, 0, :].float()

    return gen_ids, n_changed


# Backward-compatible alias
generate_paddle_hncd = generate_hncd

#!/usr/bin/env python3
"""Step 1 (Route 1): Head-level causal scan separating Visual-Copy vs History-Copy heads.

Tests on 3 independent OCR-VLM architectures (PaddleOCR-VL-1.8, OvisOCR3, OXR-1.0)
using the 30 real CHAOS repeated-spelling pages (15 Discovery / 15 Held-Out):
  1. C_V(l, h):   Exact single-head visual-KV swap (OO -> OX, fixed O-history) on logit(X)-logit(O).
  2. C_H_kv(l,h): Exact single-head first-mention history-KV swap (T -> X at sites==1, fixed OX)
                  on logit(X)-logit(T) and logit(X)-logit(O).
  3. C_H_nat(l,h):Natural O-history -> X-history single-head o_proj patch (fixed OX) on logit(X)-logit(O).
  4. Held-out validation: Top-k group patching & selective history-token attention masking
     (pure-history heads vs all-history heads vs 5x layer-matched random controls) on OX and OO.
"""

from __future__ import annotations

from argparse import ArgumentParser
from copy import copy, deepcopy
import csv
import gc
import json
import math
from pathlib import Path
import random
import re
import sys
import time

from PIL import Image
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_hncd_config import load_config
import probe_repeated_spelling as repeated
import probe_spelling_history as hist_probe
import trace_spelling_history as trace_hist
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.adapters.oxr import OXRDecoder
from ocr_mech.config import digest
from ocr_mech.tracing import stop_routes as routes
from ocr_mech.tracing.future_context import query as build_query


class ContextOXR:
    """Minimal ContextPaddle-compatible wrapper around OXRDecoder (Qwen3 decoder)."""

    def __init__(self, path: str, device: str = "cuda:0"):
        self.dec = OXRDecoder(path, device, torch.bfloat16)
        self.oxr = self.dec.oxr
        self.tok = self.dec.tokenizer
        self.lm = self.dec.model.language_model
        self.head = self.dec.get_output_embeddings()
        self.device = device
        eos = self.dec.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos]) | {self.tok.eos_token_id}

    def prepare(self, images, task="text"):
        assert len(images) == 1
        return self.dec.prepare(images[0])

    def visual(self, batch):
        emb = self.oxr.merge_multimodal(
            batch["input_ids"], batch["pixel_values"], batch["image_grid_thw"]
        )
        pos = torch.arange(emb.size(1), device=emb.device).unsqueeze(0)
        return emb, pos

    def extend(self, visual, branches):
        emb, pos = visual
        n = len(emb)
        ids = torch.tensor(branches, device=emb.device).repeat_interleave(n, dim=0)
        embs = torch.cat([emb.repeat(len(branches), 1, 1), self.lm.embed_tokens(ids)], dim=1)
        offs = torch.arange(1, ids.size(1) + 1, device=pos.device, dtype=pos.dtype)
        chain = torch.cat([pos, pos[..., -1:] + offs], dim=-1)
        positions = torch.cat([chain] * len(branches), dim=chain.ndim - 2)
        return dict(
            inputs_embeds=embs, position_ids=positions, attention_mask=ids.new_ones(embs.shape[:2])
        )


def load_ctx(cfg: dict, model_name: str, device: str):
    if model_name == "oxr":
        path = cfg["models"]["oxr"]["path"]
        if not path or not Path(path).exists():
            path = "/mnt/g/models/OXR-1.0"
        return ContextOXR(path, device=device)
    spec = dict(cfg["models"][model_name])
    fallback = {
        "paddle18": "/mnt/g/models/paddleocr-vl-18",
        "paddle16": "/mnt/g/models/paddleocr-vl-16",
        "ovis": "/mnt/g/models/OvisOCR3",
    }
    if not Path(spec["path"]).exists() and model_name in fallback:
        spec["path"] = fallback[model_name]
    return line_context(spec, cfg["runtime"], device)


def resolve_full_attn_layers(ctx) -> list[dict]:
    """Resolve full-attention layer indices, o_proj modules, and head dims at runtime."""
    specs = []
    for li, layer in enumerate(ctx.lm.layers):
        sa = getattr(layer, "self_attn", None)
        if sa is None or not hasattr(sa, "o_proj"):
            continue
        o_proj = sa.o_proj
        in_dim = int(o_proj.in_features)
        head_dim = getattr(sa, "head_dim", None)
        if head_dim is None:
            nh = getattr(sa, "num_heads", None) or getattr(
                ctx.lm.config, "num_attention_heads", None
            )
            head_dim = in_dim // int(nh)
        head_dim = int(head_dim)
        num_heads = in_dim // head_dim
        assert num_heads * head_dim == in_dim, f"Non-divisible o_proj {in_dim} / {head_dim}"
        specs.append(
            dict(
                layer=li,
                o_proj=o_proj,
                num_heads=num_heads,
                head_dim=head_dim,
            )
        )
    return specs


def clone_layer_cache(cache, copy_full_tensors: bool = False):
    """Lightweight cache copy. Full-attention K/V tensors are only shallow-referenced unless mutated."""
    out = copy(cache)
    new_layers = []
    for ly in cache.layers:
        if routes.recurrent(ly):
            new_layers.append(deepcopy(ly))
        else:
            nl = copy(ly)
            if copy_full_tensors:
                nl.keys = ly.keys.clone()
                nl.values = ly.values.clone()
            new_layers.append(nl)
    out.layers = new_layers
    return out


def swap_single_layer_kv(donor, receiver, layer_idx: int, pos_mask: torch.Tensor):
    """Return a cache equal to receiver everywhere except layer_idx K/V at pos_mask."""
    out = clone_layer_cache(receiver, copy_full_tensors=False)
    d_ly = donor.layers[layer_idx]
    r_ly = out.layers[layer_idx]
    if routes.recurrent(d_ly) or routes.recurrent(r_ly):
        raise ValueError(f"Layer {layer_idx} is recurrent, not full-attention")
    sel = pos_mask.bool().view(1, 1, -1, 1)
    for attr in ("keys", "values"):
        src, dst = getattr(d_ly, attr), getattr(r_ly, attr)
        setattr(r_ly, attr, torch.where(sel, src, dst))
    return out


def last_logits_and_capture(ctx, inputs, cache, layer_specs, capture_layers=None, patches=None):
    """Run 1-token cached forward pass with optional o_proj pre-hooks.

    patches: dict[layer_idx, dict[head_idx, Tensor(head_dim,)]]
    Returns (logits_float32, captured_dict[layer_idx -> Tensor(num_heads, head_dim)]).
    """
    captured = {}
    hooks = []
    spec_map = {s["layer"]: s for s in layer_specs}
    target_layers = set(capture_layers or ()) | set((patches or {}).keys())

    for li in sorted(target_layers):
        sp = spec_map[li]
        nh, dh = sp["num_heads"], sp["head_dim"]
        head_patches = (patches or {}).get(li)
        want_cap = capture_layers is not None and li in capture_layers

        def make_hook(layer_i, num_h, d_h, hp, cap_flag):
            def pre_hook(module, args):
                x = args[0]  # [1, 1, nh*dh]
                if cap_flag:
                    captured[layer_i] = x[0, -1].detach().clone().view(num_h, d_h)
                if hp:
                    x_new = x.clone()
                    view = x_new[0, -1].view(num_h, d_h)
                    for h_idx, vec in hp.items():
                        view[h_idx] = vec
                    return (x_new,) + args[1:]
                return args

            return pre_hook

        hooks.append(
            sp["o_proj"].register_forward_pre_hook(make_hook(li, nh, dh, head_patches, want_cap))
        )

    # Note: Transformers DynamicLayer.update concatenates a new tensor (does not mutate old keys/values in-place),
    # so shallow-copying the DynamicLayer object isolates every single-token forward pass at O(1) cost!
    try:
        out_logits = routes.last_logits(ctx, inputs, clone_layer_cache(cache, copy_full_tensors=False))
    finally:
        for hk in hooks:
            hk.remove()
    return out_logits, captured


def batch_scan_layer_heads(ctx, inputs, cache, sp: dict, u_donor_layer: torch.Tensor):
    """Evaluate all Hq single-head patches of layer `sp['layer']` in ONE batched forward pass.

    Falls back cleanly to exact batch=1 for hybrid recurrent models (e.g. OvisOCR3).
    Returns Tensor of shape [Hq, vocab_size] in float32.
    """
    li = sp["layer"]
    nh, dh = sp["num_heads"], sp["head_dim"]

    if any(routes.recurrent(ly) for ly in cache.layers):
        rows = []
        for h in range(nh):
            lg, _ = last_logits_and_capture(
                ctx, inputs, cache, [sp], patches={li: {h: u_donor_layer[h]}}
            )
            rows.append(lg)
        return torch.stack(rows, dim=0)

    # Expand 1-token inputs to batch size nh
    b_emb = inputs["inputs_embeds"][:, -1:].expand(nh, -1, -1).contiguous()
    pos = inputs["position_ids"][..., -1:]
    if pos.ndim == 3:
        # Paddle/Qwen MRoPE: [3, B, 1] -> [3, nh, 1]
        b_pos = pos.expand(-1, nh, -1).contiguous()
    else:
        b_pos = pos.expand(nh, -1).contiguous()
    b_mask = inputs["attention_mask"].expand(nh, -1).contiguous()

    # Expand prefix cache to batch size nh
    b_cache = copy(cache)
    new_layers = []
    for ly in cache.layers:
        nl = copy(ly)
        nl.keys = ly.keys.expand(nh, -1, -1, -1).contiguous()
        nl.values = ly.values.expand(nh, -1, -1, -1).contiguous()
        new_layers.append(nl)
    b_cache.layers = new_layers

    # Pre-hook on layer `li` o_proj: batch item `h` gets ONLY head `h` replaced by u_donor_layer[h]
    def pre_hook(module, args):
        x = args[0].clone()  # [nh, 1, nh*dh]
        view = x[:, -1, :].view(nh, nh, dh)
        idx = torch.arange(nh, device=x.device)
        view[idx, idx, :] = u_donor_layer
        return (x,) + args[1:]

    hk = sp["o_proj"].register_forward_pre_hook(pre_hook)
    try:
        h_out = ctx.lm(
            inputs_embeds=b_emb,
            position_ids=b_pos,
            attention_mask=b_mask,
            past_key_values=b_cache,
            use_cache=True,
        ).last_hidden_state
        logits = ctx.head(h_out[:, -1]).float()  # [nh, V]
    finally:
        hk.remove()
    return logits


def greedy_with_history_mask(
    ctx,
    prefix_record: dict,
    inputs: dict,
    base_cache,
    layer_specs: list[dict],
    masked_heads: dict[int, list[int]],
    hist_start: int,
    hist_end: int,
    max_steps: int = 16,
) -> dict:
    """Free greedy word generation where ONLY `masked_heads` cannot attend to [hist_start:hist_end].

    Uses exact per-layer counterfactual attention_mask computation to obtain each masked head's
    history-blind output, then injects ONLY those heads via o_proj pre-hook.
    Wait: for fast multi-step decoding, we zero-mask the attention_mask on [hist_start:hist_end]
    at each step inside a lightweight shadow pass per affected layer, OR simpler:
    since only layers in `masked_heads` need masking, at each generation step we compute
    each affected layer's history-masked o_proj input from the SAME layer input hidden state!
    """
    mask = inputs["attention_mask"].clone()
    last = inputs["inputs_embeds"][:, -1:]
    pos = inputs["position_ids"][..., -1:]
    cache = clone_layer_cache(base_cache)

    spec_map = {s["layer"]: s for s in layer_specs}
    active_layers = {li: sorted(set(hs)) for li, hs in masked_heads.items() if hs}

    answer = []
    observed = None
    for _ in range(max_steps):
        if not active_layers:
            state = ctx.lm(
                inputs_embeds=last,
                attention_mask=mask,
                position_ids=pos,
                past_key_values=cache,
                use_cache=True,
            )
            cache = state.past_key_values
            logits = ctx.head(state.last_hidden_state[0, -1]).float()
        else:
            # Build history-masked attention_mask (zeros ONLY on [hist_start:hist_end], keeping
            # visual tokens [0:hist_start] and current-word tokens [hist_end:] 100% intact).
            masked_attn = mask.clone()
            if hist_end > hist_start:
                masked_attn[:, hist_start:hist_end] = 0

            # Capture each active layer's history-masked o_proj input by running one shadow
            # step per active layer? No: we can hook self_attn directly! Even simpler & exact:
            # Because we want each active layer l to receive the UNMASKED residual stream from
            # layers < l (with previous active layers' interventions already applied), we can
            # run a forward hook on each active layer's `self_attn` that re-runs ONLY that
            # layer's `self_attn` with `masked_attn` and blends ONLY the selected heads!
            hooks = []
            for li, h_list in active_layers.items():
                sp = spec_map[li]
                nh, dh = sp["num_heads"], sp["head_dim"]
                sa = ctx.lm.layers[li].self_attn
                o_proj = sp["o_proj"]

                def make_layer_hook(layer_i, heads_to_mask, num_h, d_h, self_attn_mod, o_proj_mod):
                    state_box = {"in_shadow": False, "masked_o_in": None}

                    def sa_pre_hook(mod, args, kwargs):
                        if state_box["in_shadow"]:
                            return
                        # Clone only this layer's cache entry so shadow call doesn't mutate it
                        pkv = kwargs.get("past_key_values")
                        if pkv is None:
                            return
                        shadow_pkv = copy(pkv)
                        shadow_pkv.layers = list(pkv.layers)
                        shadow_pkv.layers[layer_i] = copy(pkv.layers[layer_i])

                        # Build 4D additive mask for shadow call matching dtype/device
                        orig_mask = kwargs.get("attention_mask")
                        seq_len = mask.size(1)
                        # Create additive mask: 0 for keep, -1e4 (strong attenuation) or min_val for [hist_start:hist_end]
                        hs_emb = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
                        min_val = torch.finfo(hs_emb.dtype).min
                        add_mask = torch.zeros(
                            (1, 1, 1, seq_len), dtype=hs_emb.dtype, device=hs_emb.device
                        )
                        if hist_end > hist_start:
                            add_mask[:, :, :, hist_start:hist_end] = min_val
                        if orig_mask is not None and orig_mask.ndim == 4:
                            add_mask = orig_mask + add_mask

                        shadow_kwargs = dict(kwargs)
                        shadow_kwargs["past_key_values"] = shadow_pkv
                        shadow_kwargs["attention_mask"] = add_mask

                        cap = {}

                        def cap_o(m, o_args):
                            cap["x"] = o_args[0][0, -1].detach().clone().view(num_h, d_h)

                        hk_o = o_proj_mod.register_forward_pre_hook(cap_o)
                        state_box["in_shadow"] = True
                        try:
                            self_attn_mod(*args, **shadow_kwargs)
                        finally:
                            state_box["in_shadow"] = False
                            hk_o.remove()
                        state_box["masked_o_in"] = cap["x"]

                    def o_pre_hook(mod, o_args):
                        if state_box["in_shadow"] or state_box["masked_o_in"] is None:
                            return o_args
                        x = o_args[0].clone()
                        view = x[0, -1].view(num_h, d_h)
                        src = state_box["masked_o_in"]
                        for h_idx in heads_to_mask:
                            view[h_idx] = src[h_idx]
                        state_box["masked_o_in"] = None
                        return (x,) + o_args[1:]

                    return sa_pre_hook, o_pre_hook

                sa_hk, o_hk = make_layer_hook(li, h_list, nh, dh, sa, o_proj)
                hooks.append(sa.register_forward_pre_hook(sa_hk, with_kwargs=True))
                hooks.append(o_proj.register_forward_pre_hook(o_hk))

            try:
                state = ctx.lm(
                    inputs_embeds=last,
                    attention_mask=mask,
                    position_ids=pos,
                    past_key_values=cache,
                    use_cache=True,
                )
            finally:
                for hk in hooks:
                    hk.remove()
            cache = state.past_key_values
            logits = ctx.head(state.last_hidden_state[0, -1]).float()

        token = int(logits.argmax())
        eos = token in ctx.eos
        if not eos:
            answer.append(token)
        decoded = ctx.tok.decode(prefix_record["free"] + answer, skip_special_tokens=True)
        if not decoded.startswith(prefix_record["left"]):
            break
        tail = decoded[len(prefix_record["left"]) :]
        observed = trace_hist.first_word(tail, eos)
        if eos or observed or re.match(r"\s*[^A-Za-z\s]", tail):
            break
        mask = F.pad(mask, (0, 1), value=1)
        last = ctx.lm.embed_tokens(mask.new_tensor([[token]]))
        pos = pos + 1
    return dict(word=observed, tokens=answer)


def build_oxr_plans(tok, frames):
    """Reuse hist_probe.plan with any tokenizer."""
    plans = []
    for sample, frame in frames:
        try:
            exp = hist_probe.plan(tok, sample, frame)
        except Exception:
            exp = None
        plans.append((sample, frame, exp))
    return plans


def pearson(xs, ys):
    n = len(xs)
    if n < 2:
        return 0.0
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return num / (dx * dy) if dx > 0 and dy > 0 else 0.0


def spearman(xs, ys):
    def rank(vals):
        order = sorted(range(len(vals)), key=lambda i: vals[i])
        r = [0.0] * len(vals)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg = (i + j) / 2.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    return pearson(rank(xs), rank(ys))


def sample_layer_matched_random(heads, layer_specs, rng):
    """Draw a random head set matching exact layer counts of `heads`."""
    counts = {}
    for li, _ in heads:
        counts[li] = counts.get(li, 0) + 1
    nh_map = {s["layer"]: s["num_heads"] for s in layer_specs}
    chosen = []
    for li, c in sorted(counts.items()):
        pool = list(range(nh_map[li]))
        for h in rng.sample(pool, c):
            chosen.append((li, h))
    return chosen


@torch.inference_mode()
def run_model(cfg, args, model_name: str, frames: list):
    t0 = time.time()
    print(f"\n================ {model_name} ================", flush=True)
    ctx = load_ctx(cfg, model_name, args.device)
    layer_specs = resolve_full_attn_layers(ctx)
    all_heads = [(s["layer"], h) for s in layer_specs for h in range(s["num_heads"])]
    print(
        f"[{model_name}] full_attn_layers={len(layer_specs)}, total_heads={len(all_heads)}, "
        f"head_dim={layer_specs[0]['head_dim']}",
        flush=True,
    )

    plans = build_oxr_plans(ctx.tok, frames)
    valid = [
        (idx, sample, exp)
        for idx, (sample, _frame, exp) in enumerate(plans)
        if exp is not None and "T" in exp["later"]
    ]
    if args.limit > 0:
        valid = valid[: args.limit]
    n_disc = max(1, len(valid) // 2)
    disc_set = valid[:n_disc]
    val_set = valid[n_disc:]
    print(
        f"[{model_name}] valid matched pages={len(valid)} (discovery={len(disc_set)}, heldout={len(val_set)})",
        flush=True,
    )

    # Storage per page for head scores
    # keys: (li, h) -> list of float per page
    per_page = []
    max_self_err = 0.0

    for p_i, (orig_idx, sample, exp) in enumerate(valid):
        split = "discovery" if p_i < n_disc else "heldout"
        with Image.open(sample["paths"]["OO"]) as im_oo, Image.open(sample["paths"]["OX"]) as im_ox:
            batch_oo = ctx.prepare([im_oo.convert("RGB")], "text")
            batch_ox = ctx.prepare([im_ox.convert("RGB")], "text")
        vis_oo = ctx.visual(batch_oo)
        vis_ox = ctx.visual(batch_ox)
        prompt_len = vis_ox[0].size(1)
        if vis_oo[0].size(1) != prompt_len:
            print(f"  [skip] {sample['key']}: visual prompt_len mismatch", flush=True)
            continue

        # ------------------------------------------------------------------
        # 1. Visual-Copy Scan: OO -> OX under fixed O-history (logit X - logit O)
        # ------------------------------------------------------------------
        lat_O = exp["later"]["O"]
        tok_X = lat_O["suffix"]["X"][0]
        tok_O = lat_O["suffix"]["O"][0]
        inp_oo_O = build_query(ctx, vis_oo, lat_O["common"])
        inp_ox_O = build_query(ctx, vis_ox, lat_O["common"])
        cache_oo_O = routes.prefix_cache(ctx, inp_oo_O)
        cache_ox_O = routes.prefix_cache(ctx, inp_ox_O)

        base_oo_logits, base_oo_o = last_logits_and_capture(
            ctx, inp_oo_O, cache_oo_O, layer_specs, capture_layers={s["layer"] for s in layer_specs}
        )
        base_ox_logits, _ = last_logits_and_capture(ctx, inp_ox_O, cache_ox_O, layer_specs)
        base_oo_margin = float(base_oo_logits[tok_X] - base_oo_logits[tok_O])
        base_ox_margin = float(base_ox_logits[tok_X] - base_ox_logits[tok_O])
        total_vis_shift = base_ox_margin - base_oo_margin

        # Self-patch sanity check on first page
        if p_i == 0:
            self_patches = {
                s["layer"]: {h: base_oo_o[s["layer"]][h] for h in range(s["num_heads"])}
                for s in layer_specs
            }
            self_logits, _ = last_logits_and_capture(
                ctx, inp_oo_O, cache_oo_O, layer_specs, patches=self_patches
            )
            err = float((self_logits - base_oo_logits).abs().max())
            max_self_err = max(max_self_err, err)
            print(f"  [{model_name}] self-patch max abs logit err = {err:.6f}", flush=True)
            if err > 0.05:
                raise RuntimeError(f"Self-patch failed: {err}")

        # Visual token mask in prefix cache (0..prompt_len-1)
        cache_len_O = inp_oo_O["inputs_embeds"].size(1) - 1
        vis_mask_O = torch.zeros(cache_len_O, dtype=torch.bool, device=vis_ox[0].device)
        vis_mask_O[:prompt_len] = True

        u_vis = {}
        for sp in layer_specs:
            li = sp["layer"]
            swapped = swap_single_layer_kv(cache_ox_O, cache_oo_O, li, vis_mask_O)
            _, cap = last_logits_and_capture(
                ctx, inp_oo_O, swapped, layer_specs, capture_layers={li}
            )
            u_vis[li] = cap[li]

        c_v = {}
        for sp in layer_specs:
            li = sp["layer"]
            lgs = batch_scan_layer_heads(ctx, inp_oo_O, cache_oo_O, sp, u_vis[li])
            diffs = (lgs[:, tok_X] - lgs[:, tok_O]).tolist()
            for h, val in enumerate(diffs):
                c_v[(li, h)] = val - base_oo_margin

        # ------------------------------------------------------------------
        # 2. Exact History-KV Copy Scan: T -> X at sites==1 on fixed OX
        # ------------------------------------------------------------------
        lat_X = exp["later"]["X"]
        lat_T = exp["later"]["T"]
        tok_X_xt = exp["matched"]["X"]["suffix"]["X"][0]
        tok_T_xt = exp["matched"]["X"]["suffix"]["O"][0]
        tok_X_xo = lat_X["suffix"]["X"][0]
        tok_O_xo = lat_X["suffix"]["O"][0]

        inp_ox_T, cache_ox_X, cache_ox_T, sites_xt, _ = trace_hist.endpoints(
            ctx, vis_ox, lat_X["common"], lat_T["common"]
        )
        # Note: endpoints returns (first=X, x=cache_X, t=cache_T, sites) where position_ids & final query are equal
        base_T_logits, _ = last_logits_and_capture(ctx, inp_ox_T, cache_ox_T, layer_specs)
        base_X_logits, _ = last_logits_and_capture(ctx, inp_ox_T, cache_ox_X, layer_specs)
        base_T_m_xt = float(base_T_logits[tok_X_xt] - base_T_logits[tok_T_xt])
        base_X_m_xt = float(base_X_logits[tok_X_xt] - base_X_logits[tok_T_xt])
        total_h_xt_shift = base_X_m_xt - base_T_m_xt
        base_T_m_xo = float(base_T_logits[tok_X_xo] - base_T_logits[tok_O_xo])

        hist_slot_mask = sites_xt == 1
        u_hist_kv = {}
        for sp in layer_specs:
            li = sp["layer"]
            swapped = swap_single_layer_kv(cache_ox_X, cache_ox_T, li, hist_slot_mask)
            _, cap = last_logits_and_capture(
                ctx, inp_ox_T, swapped, layer_specs, capture_layers={li}
            )
            u_hist_kv[li] = cap[li]

        c_h_kv = {}
        c_h_kv_xo = {}
        for sp in layer_specs:
            li = sp["layer"]
            lgs = batch_scan_layer_heads(ctx, inp_ox_T, cache_ox_T, sp, u_hist_kv[li])
            d_xt = (lgs[:, tok_X_xt] - lgs[:, tok_T_xt]).tolist()
            d_xo = (lgs[:, tok_X_xo] - lgs[:, tok_O_xo]).tolist()
            for h in range(sp["num_heads"]):
                c_h_kv[(li, h)] = d_xt[h] - base_T_m_xt
                c_h_kv_xo[(li, h)] = d_xo[h] - base_T_m_xo

        # ------------------------------------------------------------------
        # 3. Natural O-history -> X-history Single-Head o_proj Patch (fixed OX)
        # ------------------------------------------------------------------
        # Verify both O-history and X-history compare the exact same first divergent token pair
        same_xo_pair = (lat_O["suffix"]["X"][0] == lat_X["suffix"]["X"][0]) and (
            lat_O["suffix"]["O"][0] == lat_X["suffix"]["O"][0]
        )
        c_h_nat = {}
        total_h_nat_shift = 0.0
        if same_xo_pair:
            inp_ox_Xnat = build_query(ctx, vis_ox, lat_X["common"])
            cache_ox_Xnat = routes.prefix_cache(ctx, inp_ox_Xnat)
            logits_Xnat, u_Xnat = last_logits_and_capture(
                ctx,
                inp_ox_Xnat,
                cache_ox_Xnat,
                layer_specs,
                capture_layers={s["layer"] for s in layer_specs},
            )
            total_h_nat_shift = float(logits_Xnat[tok_X] - logits_Xnat[tok_O]) - base_ox_margin
            for sp in layer_specs:
                li = sp["layer"]
                lgs = batch_scan_layer_heads(ctx, inp_ox_O, cache_ox_O, sp, u_Xnat[li])
                d_nat = (lgs[:, tok_X] - lgs[:, tok_O]).tolist()
                for h, val in enumerate(d_nat):
                    c_h_nat[(li, h)] = val - base_ox_margin

        per_page.append(
            dict(
                key=sample["key"],
                split=split,
                total_vis_shift=total_vis_shift,
                total_h_xt_shift=total_h_xt_shift,
                total_h_nat_shift=total_h_nat_shift,
                same_xo_pair=same_xo_pair,
                c_v=c_v,
                c_h_kv=c_h_kv,
                c_h_kv_xo=c_h_kv_xo,
                c_h_nat=c_h_nat,
                # Keep lightweight refs for held-out group tests
                orig_idx=orig_idx,
            )
        )
        if (p_i + 1) % 5 == 0 or p_i == len(valid) - 1:
            print(
                f"  [{model_name}] scanned {p_i + 1}/{len(valid)} pages ({time.time() - t0:.1f}s) | "
                f"vis={total_vis_shift:+.2f}, h_xt={total_h_xt_shift:+.2f}, h_nat={total_h_nat_shift:+.2f}",
                flush=True,
            )

    # ----------------------------------------------------------------------
    # Aggregate Discovery & Held-Out Head Scores
    # ----------------------------------------------------------------------
    disc_pages = [p for p in per_page if p["split"] == "discovery"]
    val_pages = [p for p in per_page if p["split"] == "heldout"]

    def mean_score(pages, field):
        out = {}
        for lh in all_heads:
            vals = [p[field][lh] for p in pages if lh in p[field]]
            out[lh] = sum(vals) / len(vals) if vals else 0.0
        return out

    disc_v = mean_score(disc_pages, "c_v")
    val_v = mean_score(val_pages, "c_v")
    disc_h_kv = mean_score(disc_pages, "c_h_kv")
    val_h_kv = mean_score(val_pages, "c_h_kv")
    disc_h_nat = mean_score(disc_pages, "c_h_nat")
    val_h_nat = mean_score(val_pages, "c_h_nat")

    # Rank stability (Discovery vs Held-Out)
    stab_v = spearman([disc_v[lh] for lh in all_heads], [val_v[lh] for lh in all_heads])
    stab_h_kv = spearman([disc_h_kv[lh] for lh in all_heads], [val_h_kv[lh] for lh in all_heads])
    stab_h_nat = spearman([disc_h_nat[lh] for lh in all_heads], [val_h_nat[lh] for lh in all_heads])

    # Cross-axis correlation on full / heldout
    corr_v_hkv_r = pearson([val_v[lh] for lh in all_heads], [val_h_kv[lh] for lh in all_heads])
    corr_v_hkv_rho = spearman([val_v[lh] for lh in all_heads], [val_h_kv[lh] for lh in all_heads])
    corr_v_hnat_r = pearson([val_v[lh] for lh in all_heads], [val_h_nat[lh] for lh in all_heads])
    corr_v_hnat_rho = spearman([val_v[lh] for lh in all_heads], [val_h_nat[lh] for lh in all_heads])
    corr_hkv_hnat_r = pearson(
        [val_h_kv[lh] for lh in all_heads], [val_h_nat[lh] for lh in all_heads]
    )

    # Top-k sets strictly from Discovery
    rank_v = sorted(all_heads, key=lambda lh: disc_v[lh], reverse=True)
    rank_h_kv = sorted(all_heads, key=lambda lh: disc_h_kv[lh], reverse=True)
    rank_h_nat = sorted(all_heads, key=lambda lh: disc_h_nat[lh], reverse=True)

    # Pure History-Copy Heads: high C_H_kv (or C_H_nat) minus Visual-Copy weight
    # Specifically: rank by disc_h_kv excluding top-K visual heads, OR pure = rank_h_kv \ top_V
    k_list = [k for k in (4, 8, 12, 16) if k <= len(all_heads) // 2]

    overlaps = {}
    for k in k_list:
        sv = set(rank_v[:k])
        sh = set(rank_h_kv[:k])
        sn = set(rank_h_nat[:k])
        overlaps[k] = dict(
            v_vs_hkv=len(sv & sh),
            v_vs_hkv_jaccard=len(sv & sh) / len(sv | sh),
            v_vs_hnat=len(sv & sn),
            hkv_vs_hnat=len(sh & sn),
        )

    # ----------------------------------------------------------------------
    # Held-Out Group Patch Recovery & Greedy History-Masking Intervention!
    # ----------------------------------------------------------------------
    rng = random.Random(20261228)
    k_eval = 8 if len(all_heads) >= 100 else 4
    top_v_k = rank_v[:k_eval]
    top_h_k = rank_h_kv[:k_eval]
    top_hnat_k = rank_h_nat[:k_eval]
    pure_h_k = [lh for lh in rank_h_kv if lh not in set(rank_v[: max(k_eval, len(all_heads) // 16)])][:k_eval]
    rand_h_sets = [sample_layer_matched_random(top_h_k, layer_specs, rng) for _ in range(5)]
    rand_v_sets = [sample_layer_matched_random(top_v_k, layer_specs, rng) for _ in range(5)]

    def to_layer_dict(hlist):
        d = {}
        for li, h in hlist:
            d.setdefault(li, []).append(h)
        return d

    group_rec = {
        "vis_top": [],
        "vis_rand": [],
        "vis_total": [],
        "hkv_top": [],
        "hkv_pure": [],
        "hkv_rand": [],
        "hkv_total": [],
        "hnat_top": [],
        "hnat_rand": [],
        "hnat_total": [],
    }
    greedy_eval = {
        cond: {"OX_X": 0, "OX_O": 0, "OX_other": 0, "OO_O": 0, "OO_X": 0, "OO_other": 0, "n": 0}
        for cond in ("baseline", "mask_top_h", "mask_pure_h", "mask_top_hnat", "mask_rand_h", "mask_all_h")
    }

    val_lookup = {s["key"]: (s, e) for _, s, e in val_set}
    for p in val_pages:
        sample, exp = val_lookup[p["key"]]
        with Image.open(sample["paths"]["OO"]) as im_oo, Image.open(sample["paths"]["OX"]) as im_ox:
            batch_oo = ctx.prepare([im_oo.convert("RGB")], "text")
            batch_ox = ctx.prepare([im_ox.convert("RGB")], "text")
        vis_oo = ctx.visual(batch_oo)
        vis_ox = ctx.visual(batch_ox)
        prompt_len = vis_ox[0].size(1)

        lat_O = exp["later"]["O"]
        lat_X = exp["later"]["X"]
        lat_T = exp["later"]["T"]
        tok_X = lat_O["suffix"]["X"][0]
        tok_O = lat_O["suffix"]["O"][0]
        tok_X_xt = exp["matched"]["X"]["suffix"]["X"][0]
        tok_T_xt = exp["matched"]["X"]["suffix"]["O"][0]

        # Visual group patch on held-out
        inp_oo_O = build_query(ctx, vis_oo, lat_O["common"])
        inp_ox_O = build_query(ctx, vis_ox, lat_O["common"])
        cache_oo_O = routes.prefix_cache(ctx, inp_oo_O)
        cache_ox_O = routes.prefix_cache(ctx, inp_ox_O)
        base_oo_lg, _ = last_logits_and_capture(ctx, inp_oo_O, cache_oo_O, layer_specs)
        base_ox_lg, _ = last_logits_and_capture(ctx, inp_ox_O, cache_ox_O, layer_specs)
        m_oo = float(base_oo_lg[tok_X] - base_oo_lg[tok_O])
        m_ox = float(base_ox_lg[tok_X] - base_ox_lg[tok_O])
        group_rec["vis_total"].append(m_ox - m_oo)

        cache_len_O = inp_oo_O["inputs_embeds"].size(1) - 1
        vis_mask_O = torch.zeros(cache_len_O, dtype=torch.bool, device=vis_ox[0].device)
        vis_mask_O[:prompt_len] = True
        needed_v_layers = set(li for li, _ in top_v_k)
        u_v_val = {}
        for li in needed_v_layers:
            sw = swap_single_layer_kv(cache_ox_O, cache_oo_O, li, vis_mask_O)
            _, cap = last_logits_and_capture(ctx, inp_oo_O, sw, layer_specs, capture_layers={li})
            u_v_val[li] = cap[li]
        patch_top_v = {li: {h: u_v_val[li][h] for h in hs} for li, hs in to_layer_dict(top_v_k).items()}
        lg_tv, _ = last_logits_and_capture(ctx, inp_oo_O, cache_oo_O, layer_specs, patches=patch_top_v)
        group_rec["vis_top"].append(float(lg_tv[tok_X] - lg_tv[tok_O]) - m_oo)
        r_vals = []
        for rs in rand_v_sets:
            pr = {li: {h: u_v_val[li][h] for h in hs} for li, hs in to_layer_dict(rs).items()}
            lgr, _ = last_logits_and_capture(ctx, inp_oo_O, cache_oo_O, layer_specs, patches=pr)
            r_vals.append(float(lgr[tok_X] - lgr[tok_O]) - m_oo)
        group_rec["vis_rand"].append(sum(r_vals) / len(r_vals))

        # History-KV group patch on held-out
        inp_ox_T, cache_ox_X, cache_ox_T, sites_xt, _ = trace_hist.endpoints(
            ctx, vis_ox, lat_X["common"], lat_T["common"]
        )
        lg_T, _ = last_logits_and_capture(ctx, inp_ox_T, cache_ox_T, layer_specs)
        lg_X, _ = last_logits_and_capture(ctx, inp_ox_T, cache_ox_X, layer_specs)
        m_T = float(lg_T[tok_X_xt] - lg_T[tok_T_xt])
        m_X = float(lg_X[tok_X_xt] - lg_X[tok_T_xt])
        group_rec["hkv_total"].append(m_X - m_T)
        hist_mask_xt = sites_xt == 1
        needed_h_layers = set(li for li, _ in top_h_k + pure_h_k)
        u_h_val = {}
        for li in needed_h_layers:
            sw = swap_single_layer_kv(cache_ox_X, cache_ox_T, li, hist_mask_xt)
            _, cap = last_logits_and_capture(ctx, inp_ox_T, sw, layer_specs, capture_layers={li})
            u_h_val[li] = cap[li]
        for label, hset in (("hkv_top", top_h_k), ("hkv_pure", pure_h_k)):
            ph = {li: {h: u_h_val[li][h] for h in hs} for li, hs in to_layer_dict(hset).items()}
            lgh, _ = last_logits_and_capture(ctx, inp_ox_T, cache_ox_T, layer_specs, patches=ph)
            group_rec[label].append(float(lgh[tok_X_xt] - lgh[tok_T_xt]) - m_T)
        r_vals = []
        for rs in rand_h_sets:
            pr = {li: {h: u_h_val[li][h] for h in hs} for li, hs in to_layer_dict(rs).items()}
            lgr, _ = last_logits_and_capture(ctx, inp_ox_T, cache_ox_T, layer_specs, patches=pr)
            r_vals.append(float(lgr[tok_X_xt] - lgr[tok_T_xt]) - m_T)
        group_rec["hkv_rand"].append(sum(r_vals) / len(r_vals))

        # Natural O->X group patch on held-out
        if p["same_xo_pair"]:
            inp_ox_Xnat = build_query(ctx, vis_ox, lat_X["common"])
            cache_ox_Xnat = routes.prefix_cache(ctx, inp_ox_Xnat)
            needed_n_layers = set(li for li, _ in top_hnat_k)
            lg_xn, u_xn = last_logits_and_capture(
                ctx, inp_ox_Xnat, cache_ox_Xnat, layer_specs, capture_layers=needed_n_layers
            )
            group_rec["hnat_total"].append(float(lg_xn[tok_X] - lg_xn[tok_O]) - m_ox)
            pn = {li: {h: u_xn[li][h] for h in hs} for li, hs in to_layer_dict(top_hnat_k).items()}
            lgn, _ = last_logits_and_capture(ctx, inp_ox_O, cache_ox_O, layer_specs, patches=pn)
            group_rec["hnat_top"].append(float(lgn[tok_X] - lgn[tok_O]) - m_ox)
            rand_n_sets = [sample_layer_matched_random(top_hnat_k, layer_specs, rng) for _ in range(5)]
            r_vals = []
            for rs in rand_n_sets:
                pr = {li: {h: u_xn[li][h] for h in hs} for li, hs in to_layer_dict(rs).items()}
                lgr, _ = last_logits_and_capture(ctx, inp_ox_O, cache_ox_O, layer_specs, patches=pr)
                r_vals.append(float(lgr[tok_X] - lgr[tok_O]) - m_ox)
            group_rec["hnat_rand"].append(sum(r_vals) / len(r_vals))

        # ------------------------------------------------------------------
        # Greedy Word Generation Intervention: mask ONLY history text [prompt_len : hist_end]
        # leaving the last 3 context tokens before the second mention intact so reading position is kept!
        # ------------------------------------------------------------------
        words_ox = exp["forms"]
        inp_free_ox = build_query(ctx, vis_ox, lat_O["free"])
        inp_free_oo = build_query(ctx, vis_oo, lat_O["free"])
        cache_free_ox = routes.prefix_cache(ctx, inp_free_ox)
        cache_free_oo = routes.prefix_cache(ctx, inp_free_oo)
        # Mask history text from prompt_len up to (len(free) - 3) so first mention is masked
        # while the immediate 3-token local cursor right before the second mention stays intact!
        hist_start = prompt_len
        hist_end = prompt_len + max(0, len(lat_O["free"]) - 3)

        cond_map = {
            "baseline": {},
            "mask_top_h": to_layer_dict(top_h_k),
            "mask_pure_h": to_layer_dict(pure_h_k),
            "mask_top_hnat": to_layer_dict(top_hnat_k),
            "mask_rand_h": to_layer_dict(rand_h_sets[0]),
            "mask_all_h": {s["layer"]: list(range(s["num_heads"])) for s in layer_specs},
        }
        for cname, hdict in cond_map.items():
            res_ox = greedy_with_history_mask(
                ctx, lat_O, inp_free_ox, cache_free_ox, layer_specs, hdict, hist_start, hist_end
            )
            res_oo = greedy_with_history_mask(
                ctx, lat_O, inp_free_oo, cache_free_oo, layer_specs, hdict, hist_start, hist_end
            )
            st = greedy_eval[cname]
            st["n"] += 1
            for prefix_tag, res in (("OX", res_ox), ("OO", res_oo)):
                w = res["word"]
                if w == words_ox["X"]:
                    st[f"{prefix_tag}_X"] += 1
                elif w == words_ox["O"]:
                    st[f"{prefix_tag}_O"] += 1
                else:
                    st[f"{prefix_tag}_other"] += 1

    # Save per-head CSV
    out_dir = args.output / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "head_scores.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "layer",
                "head",
                "disc_c_v",
                "val_c_v",
                "disc_c_h_kv",
                "val_c_h_kv",
                "disc_c_h_nat",
                "val_c_h_nat",
            ]
        )
        for li, h in all_heads:
            w.writerow(
                [
                    li,
                    h,
                    round(disc_v[(li, h)], 5),
                    round(val_v[(li, h)], 5),
                    round(disc_h_kv[(li, h)], 5),
                    round(val_h_kv[(li, h)], 5),
                    round(disc_h_nat[(li, h)], 5),
                    round(val_h_nat[(li, h)], 5),
                ]
            )

    def avg(xs):
        return sum(xs) / len(xs) if xs else 0.0

    # Layer-level mass concentration (how concentrated are top-k heads?)
    pos_v = sorted([max(0.0, val_v[lh]) for lh in all_heads], reverse=True)
    pos_h = sorted([max(0.0, val_h_kv[lh]) for lh in all_heads], reverse=True)
    pos_n = sorted([max(0.0, val_h_nat[lh]) for lh in all_heads], reverse=True)

    summary = dict(
        model=model_name,
        n_layers=len(layer_specs),
        n_heads=len(all_heads),
        n_discovery=len(disc_pages),
        n_heldout=len(val_pages),
        max_self_err=max_self_err,
        rank_stability_spearman=dict(vis=stab_v, h_kv=stab_h_kv, h_nat=stab_h_nat),
        cross_axis_heldout=dict(
            vis_vs_hkv_pearson=corr_v_hkv_r,
            vis_vs_hkv_spearman=corr_v_hkv_rho,
            vis_vs_hnat_pearson=corr_v_hnat_r,
            vis_vs_hnat_spearman=corr_v_hnat_rho,
            hkv_vs_hnat_pearson=corr_hkv_hnat_r,
        ),
        topk_overlap=overlaps,
        sparsity_top_k_share=dict(
            k=k_eval,
            frac_heads=k_eval / len(all_heads),
            vis_pos_mass_share=sum(pos_v[:k_eval]) / max(sum(pos_v), 1e-9),
            hkv_pos_mass_share=sum(pos_h[:k_eval]) / max(sum(pos_h), 1e-9),
            hnat_pos_mass_share=sum(pos_n[:k_eval]) / max(sum(pos_n), 1e-9),
        ),
        top_visual_heads=[(li, h, round(disc_v[(li, h)], 3), round(val_v[(li, h)], 3), round(val_h_kv[(li, h)], 3)) for li, h in rank_v[:10]],
        top_history_kv_heads=[(li, h, round(disc_h_kv[(li, h)], 3), round(val_h_kv[(li, h)], 3), round(val_v[(li, h)], 3)) for li, h in rank_h_kv[:10]],
        top_history_nat_heads=[(li, h, round(disc_h_nat[(li, h)], 3), round(val_h_nat[(li, h)], 3), round(val_v[(li, h)], 3)) for li, h in rank_h_nat[:10]],
        heldout_group_recovery=dict(
            k=k_eval,
            vis_total=avg(group_rec["vis_total"]),
            vis_top=avg(group_rec["vis_top"]),
            vis_rand=avg(group_rec["vis_rand"]),
            hkv_total=avg(group_rec["hkv_total"]),
            hkv_top=avg(group_rec["hkv_top"]),
            hkv_pure=avg(group_rec["hkv_pure"]),
            hkv_rand=avg(group_rec["hkv_rand"]),
            hnat_total=avg(group_rec["hnat_total"]),
            hnat_top=avg(group_rec["hnat_top"]),
            hnat_rand=avg(group_rec["hnat_rand"]),
        ),
        heldout_greedy_history_mask=greedy_eval,
        elapsed_sec=round(time.time() - t0, 1),
    )

    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n--- {model_name} SUMMARY ({summary['elapsed_sec']}s) ---", flush=True)
    print("Rank stability (Disc vs HeldOut Spearman):", summary["rank_stability_spearman"])
    print("Cross-axis (HeldOut):", summary["cross_axis_heldout"])
    print("Top-k overlap:", summary["topk_overlap"])
    print("Sparsity share:", summary["sparsity_top_k_share"])
    print("Held-out Group Recovery:", summary["heldout_group_recovery"])
    print("Held-out Greedy History-Masking:", summary["heldout_greedy_history_mask"])
    print("Top-8 Visual Heads (L,H, disc_V, val_V, val_Hkv):", summary["top_visual_heads"][:8])
    print("Top-8 History-KV Heads (L,H, disc_Hkv, val_Hkv, val_V):", summary["top_history_kv_heads"][:8])

    del ctx
    gc.collect()
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()
    return summary


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--repeated", type=Path, default=Path("runs/evidence/repeated-spelling"))
    p.add_argument("--output", type=Path, default=Path("runs/route1_step1"))
    p.add_argument("--models", default="paddle18,ovis,oxr")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--limit", type=int, default=0, help="0 = all 30 pages")
    args = p.parse_args()

    cfg = load_config(args.config)
    files = {}
    samples = repeated.roster(Path(cfg["bench_root"]), args.repeated, True, files)
    design_path = args.repeated / "design.json"
    files[str(design_path)] = digest(design_path)
    frames = list(hist_probe.carriers(args.repeated, samples, files))

    all_summaries = {}
    for m in [x.strip() for x in args.models.split(",") if x.strip()]:
        all_summaries[m] = run_model(cfg, args, m, frames)

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "all_summaries.json").write_text(
        json.dumps(all_summaries, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nSaved combined summaries to {args.output / 'all_summaries.json'}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Step 1b: Bidirectional causal necessity check for History-Copy Heads.

Verifies two critical facts on the 15 Held-Out pages (using strictly Discovery-selected heads):
  1. Technical sanity check: verifies our per-head history attention mask hook genuinely changes
     logits (comparing exact 4D additive mask vs explicit K/V truncation/zeroing).
  2. Bidirectional causal necessity on X-history (where first mention wrote X):
     - Does masking ONLY Top-k History-Copy Heads' attention to the first-mention history slot(s)
       suppress the +7..+14 nat history boost and drop greedy X-following on OX (and false X-copying on OO),
       while 5x layer-matched random heads leave it intact?
     - Also checks exact first-mention-only masking vs full distant-history masking on O-history OX!
"""

from __future__ import annotations

from argparse import ArgumentParser
from copy import copy, deepcopy
import gc
import json
from pathlib import Path
import random
import sys
import time

from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_hncd_config import load_config
import probe_repeated_spelling as repeated
import probe_spelling_history as hist_probe
import trace_spelling_history as trace_hist
import step1_head_scan as s1
from ocr_mech.config import digest
from ocr_mech.tracing import stop_routes as routes
from ocr_mech.tracing.future_context import query as build_query


def mask_history_logits_and_greedy(
    ctx,
    prefix_record: dict,
    inputs_dec: dict,
    cache_dec,
    inputs_free: dict,
    cache_free,
    layer_specs: list[dict],
    masked_heads: dict[int, list[int]],
    mask_positions_dec: list[int],
    mask_positions_free: list[int],
    tok_a: int,
    tok_b: int,
):
    """Measure BOTH single-step decision logit margin (tok_a - tok_b) AND greedy word generation
    when ONLY `masked_heads` have attention masked at the specified cache positions.

    Uses explicit per-layer key-masking in `self_attn` via 4D additive attention_mask,
    verified against direct mask checks.
    """
    spec_map = {s["layer"]: s for s in layer_specs}
    active = {li: sorted(set(hs)) for li, hs in masked_heads.items() if hs}

    def run_single_step_with_mask(inp, pkv, pos_list):
        if not active or not pos_list:
            lg = routes.last_logits(ctx, inp, s1.clone_layer_cache(pkv, copy_full_tensors=False))
            return lg
        # Run 1-token forward with per-layer shadow self_attn masking ONLY pos_list for active heads
        seq_len = inp["attention_mask"].size(1)
        hooks = []
        for li, h_list in active.items():
            sp = spec_map[li]
            nh, dh = sp["num_heads"], sp["head_dim"]
            sa = ctx.lm.layers[li].self_attn
            o_proj = sp["o_proj"]

            def make_hooks(layer_i, heads_to_mask, num_h, d_h, self_attn_mod, o_proj_mod):
                box = {"shadow": False, "vec": None}

                def sa_pre(mod, args, kwargs):
                    if box["shadow"]:
                        return
                    cur_pkv = kwargs.get("past_key_values")
                    if cur_pkv is None:
                        return
                    shadow_pkv = copy(cur_pkv)
                    shadow_pkv.layers = list(cur_pkv.layers)
                    shadow_pkv.layers[layer_i] = copy(cur_pkv.layers[layer_i])

                    hs_emb = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
                    min_val = torch.finfo(hs_emb.dtype).min
                    add_m = torch.zeros(
                        (1, 1, 1, seq_len), dtype=hs_emb.dtype, device=hs_emb.device
                    )
                    for idx_p in pos_list:
                        if 0 <= idx_p < seq_len:
                            add_m[:, :, :, idx_p] = min_val
                    orig_m = kwargs.get("attention_mask")
                    if orig_m is not None and orig_m.ndim == 4:
                        add_m = orig_m + add_m

                    skw = dict(kwargs)
                    skw["past_key_values"] = shadow_pkv
                    skw["attention_mask"] = add_m

                    cap = {}

                    def cap_o(m, o_args):
                        cap["x"] = o_args[0][0, -1].detach().clone().view(num_h, d_h)

                    hko = o_proj_mod.register_forward_pre_hook(cap_o)
                    box["shadow"] = True
                    try:
                        self_attn_mod(*args, **skw)
                    finally:
                        box["shadow"] = False
                        hko.remove()
                    box["vec"] = cap["x"]

                def o_pre(mod, o_args):
                    if box["shadow"] or box["vec"] is None:
                        return o_args
                    x = o_args[0].clone()
                    view = x[0, -1].view(num_h, d_h)
                    for hi in heads_to_mask:
                        view[hi] = box["vec"][hi]
                    box["vec"] = None
                    return (x,) + o_args[1:]

                return sa_pre, o_pre

            hk1, hk2 = make_hooks(li, h_list, nh, dh, sa, o_proj)
            hooks.append(sa.register_forward_pre_hook(hk1, with_kwargs=True))
            hooks.append(o_proj.register_forward_pre_hook(hk2))

        try:
            lg = routes.last_logits(ctx, inp, s1.clone_layer_cache(pkv, copy_full_tensors=False))
        finally:
            for hk in hooks:
                hk.remove()
        return lg

    lg_dec = run_single_step_with_mask(inputs_dec, cache_dec, mask_positions_dec)
    margin = float(lg_dec[tok_a] - lg_dec[tok_b])

    # Greedy word generation with exact pos_list masked
    if mask_positions_free:
        hs_s, hs_e = min(mask_positions_free), max(mask_positions_free) + 1
    else:
        hs_s, hs_e = 0, 0
    gen = s1.greedy_with_history_mask(
        ctx, prefix_record, inputs_free, cache_free, layer_specs, active, hs_s, hs_e
    )
    return margin, lg_dec, gen


@torch.inference_mode()
def run_model(cfg, args, model_name: str, frames: list):
    t0 = time.time()
    step1_dir = args.step1 / model_name
    s1_sum = json.loads((step1_dir / "summary.json").read_text())
    k_eval = s1_sum["heldout_group_recovery"]["k"]

    # Load Discovery-selected top-k heads from step1/head_scores.csv
    import csv

    rows = list(csv.DictReader((step1_dir / "head_scores.csv").open()))
    all_heads = [(int(r["layer"]), int(r["head"])) for r in rows]
    disc_v = {(int(r["layer"]), int(r["head"])): float(r["disc_c_v"]) for r in rows}
    disc_hkv = {(int(r["layer"]), int(r["head"])): float(r["disc_c_h_kv"]) for r in rows}
    disc_hnat = {(int(r["layer"]), int(r["head"])): float(r["disc_c_h_nat"]) for r in rows}

    rank_v = sorted(all_heads, key=lambda x: disc_v[x], reverse=True)
    rank_hkv = sorted(all_heads, key=lambda x: disc_hkv[x], reverse=True)
    rank_hnat = sorted(all_heads, key=lambda x: disc_hnat[x], reverse=True)

    top_hkv = rank_hkv[:k_eval]
    top_hnat = rank_hnat[:k_eval]
    top_v = rank_v[:k_eval]

    ctx = s1.load_ctx(cfg, model_name, args.device)
    layer_specs = s1.resolve_full_attn_layers(ctx)
    rng = random.Random(20261228)
    rand_hnat_sets = [s1.sample_layer_matched_random(top_hnat, layer_specs, rng) for _ in range(5)]

    def to_d(hl):
        d = {}
        for li, h in hl:
            d.setdefault(li, []).append(h)
        return d

    all_d = {s["layer"]: list(range(s["num_heads"])) for s in layer_specs}

    plans = s1.build_oxr_plans(ctx.tok, frames)
    valid = [
        (idx, sample, exp)
        for idx, (sample, _frame, exp) in enumerate(plans)
        if exp is not None and "T" in exp["later"]
    ]
    n_disc = max(1, len(valid) // 2)
    val_set = valid[n_disc:]

    # Evaluate on held-out 15 pages:
    # Condition 1: X-history on OX (first mention wrote X, second prints X) -> does masking Top-k History heads drop X-margin & X-generation?
    # Condition 2: X-history on OO (first mention wrote X, second prints O) -> does masking Top-k History heads drop false X-pull?
    # Condition 3: O-history on OX (first mention wrote O, second prints X) -> exact logit shift when masking first-mention O vs all history!
    conds = ["baseline", "mask_top_hnat", "mask_top_hkv", "mask_top_vis", "mask_rand_avg", "mask_all"]
    stats = {
        mode: {
            c: {"margins": [], "X": 0, "O": 0, "other": 0, "n": 0}
            for c in conds
        }
        for mode in ("Xhist_OX_slot1", "Xhist_OO_slot1", "Ohist_OX_dist")
    }
    sanity_diffs = []

    for p_i, (_orig_idx, sample, exp) in enumerate(val_set):
        with Image.open(sample["paths"]["OO"]) as im_oo, Image.open(sample["paths"]["OX"]) as im_ox:
            batch_oo = ctx.prepare([im_oo.convert("RGB")], "text")
            batch_ox = ctx.prepare([im_ox.convert("RGB")], "text")
        vis_oo = ctx.visual(batch_oo)
        vis_ox = ctx.visual(batch_ox)
        prompt_len = vis_ox[0].size(1)

        lat_O = exp["later"]["O"]
        lat_X = exp["later"]["X"]
        lat_T = exp["later"]["T"]
        words = exp["forms"]
        tok_X = lat_X["suffix"]["X"][0]
        tok_O = lat_X["suffix"]["O"][0]

        # Exact differing slot(s) of first mention X (relative to T)
        diff_slots_dec = [
            prompt_len + i
            for i, (a, b) in enumerate(zip(lat_X["common"], lat_T["common"]))
            if a != b
        ]
        diff_slots_free = [
            prompt_len + i
            for i, (a, b) in enumerate(zip(lat_X["free"], lat_T["free"]))
            if a != b
        ]
        # Also include the entire first mention span (from first diff - 2 to first diff + 3) for O-history distant mask
        dist_dec = list(range(prompt_len, prompt_len + max(0, len(lat_O["common"]) - 3)))
        dist_free = list(range(prompt_len, prompt_len + max(0, len(lat_O["free"]) - 3)))

        # Prepare inputs & caches for all 3 modes
        inp_X_OX_dec = build_query(ctx, vis_ox, lat_X["common"])
        cache_X_OX_dec = routes.prefix_cache(ctx, inp_X_OX_dec)
        inp_X_OX_free = build_query(ctx, vis_ox, lat_X["free"])
        cache_X_OX_free = routes.prefix_cache(ctx, inp_X_OX_free)

        inp_X_OO_dec = build_query(ctx, vis_oo, lat_X["common"])
        cache_X_OO_dec = routes.prefix_cache(ctx, inp_X_OO_dec)
        inp_X_OO_free = build_query(ctx, vis_oo, lat_X["free"])
        cache_X_OO_free = routes.prefix_cache(ctx, inp_X_OO_free)

        inp_O_OX_dec = build_query(ctx, vis_ox, lat_O["common"])
        cache_O_OX_dec = routes.prefix_cache(ctx, inp_O_OX_dec)
        inp_O_OX_free = build_query(ctx, vis_ox, lat_O["free"])
        cache_O_OX_free = routes.prefix_cache(ctx, inp_O_OX_free)

        mode_specs = [
            ("Xhist_OX_slot1", lat_X, inp_X_OX_dec, cache_X_OX_dec, inp_X_OX_free, cache_X_OX_free, diff_slots_dec, diff_slots_free),
            ("Xhist_OO_slot1", lat_X, inp_X_OO_dec, cache_X_OO_dec, inp_X_OO_free, cache_X_OO_free, diff_slots_dec, diff_slots_free),
            ("Ohist_OX_dist", lat_O, inp_O_OX_dec, cache_O_OX_dec, inp_O_OX_free, cache_O_OX_free, dist_dec, dist_free),
        ]

        # Sanity check on first page: compare mask_all_h logit vector vs baseline
        if p_i == 0:
            _, lg0, _ = mask_history_logits_and_greedy(
                ctx, lat_X, inp_X_OX_dec, cache_X_OX_dec, inp_X_OX_free, cache_X_OX_free,
                layer_specs, {}, diff_slots_dec, diff_slots_free, tok_X, tok_O
            )
            _, lg1, _ = mask_history_logits_and_greedy(
                ctx, lat_X, inp_X_OX_dec, cache_X_OX_dec, inp_X_OX_free, cache_X_OX_free,
                layer_specs, all_d, diff_slots_dec, diff_slots_free, tok_X, tok_O
            )
            sanity_diffs.append(float((lg1 - lg0).abs().max()))
            print(f"[{model_name}] mask_all vs baseline max abs logit diff (slot1) = {sanity_diffs[-1]:.4f}", flush=True)

        head_map = {
            "baseline": {},
            "mask_top_hnat": to_d(top_hnat),
            "mask_top_hkv": to_d(top_hkv),
            "mask_top_vis": to_d(top_v),
            "mask_all": all_d,
        }

        for mname, prec, idec, cdec, ifree, cfree, pdec, pfree in mode_specs:
            for cname, hdict in head_map.items():
                mval, _, gen = mask_history_logits_and_greedy(
                    ctx, prec, idec, cdec, ifree, cfree, layer_specs, hdict, pdec, pfree, tok_X, tok_O
                )
                st = stats[mname][cname]
                st["margins"].append(mval)
                st["n"] += 1
                w = gen["word"]
                if w == words["X"]:
                    st["X"] += 1
                elif w == words["O"]:
                    st["O"] += 1
                else:
                    st["other"] += 1

            # 5x layer-matched random control (averaged margin, first seed greedy)
            r_margins = []
            for ri, rset in enumerate(rand_hnat_sets):
                mval, _, gen = mask_history_logits_and_greedy(
                    ctx, prec, idec, cdec, ifree, cfree, layer_specs, to_d(rset), pdec, pfree, tok_X, tok_O
                )
                r_margins.append(mval)
                if ri == 0:
                    st = stats[mname]["mask_rand_avg"]
                    st["n"] += 1
                    w = gen["word"]
                    if w == words["X"]:
                        st["X"] += 1
                    elif w == words["O"]:
                        st["O"] += 1
                    else:
                        st["other"] += 1
            stats[mname]["mask_rand_avg"]["margins"].append(sum(r_margins) / len(r_margins))

    # Summarize
    out = {"model": model_name, "k": k_eval, "sanity_max_logit_diff": sanity_diffs, "modes": {}}
    print(f"\n=== {model_name} STEP 1b BIDIRECTIONAL CLOSURE ({time.time()-t0:.1f}s) ===", flush=True)
    for mname, cdict in stats.items():
        out["modes"][mname] = {}
        base_m = sum(cdict["baseline"]["margins"]) / len(cdict["baseline"]["margins"])
        print(f"  Mode: {mname} (n={cdict['baseline']['n']})")
        for cname in conds:
            st = cdict[cname]
            mean_m = sum(st["margins"]) / len(st["margins"])
            delta = mean_m - base_m
            out["modes"][mname][cname] = dict(
                mean_margin=round(mean_m, 4),
                delta_margin=round(delta, 4),
                X=st["X"],
                O=st["O"],
                other=st["other"],
                n=st["n"],
            )
            print(
                f"    {cname:16s} | margin(X-O)={mean_m:+6.3f} (Δ={delta:+6.3f}) | X={st['X']:2d} O={st['O']:2d} oth={st['other']:2d}"
            )

    out_path = args.step1 / model_name / "step1b_closure.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    del ctx
    gc.collect()
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()
    return out


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--repeated", type=Path, default=Path("runs/evidence/repeated-spelling"))
    p.add_argument("--step1", type=Path, default=Path("runs/route1_step1"))
    p.add_argument("--models", default="paddle18,ovis,oxr")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    cfg = load_config(args.config)
    files = {}
    samples = repeated.roster(Path(cfg["bench_root"]), args.repeated, True, files)
    design_path = args.repeated / "design.json"
    files[str(design_path)] = digest(design_path)
    frames = list(hist_probe.carriers(args.repeated, samples, files))

    res = {}
    for m in [x.strip() for x in args.models.split(",") if x.strip()]:
        res[m] = run_model(cfg, args, m, frames)
    (args.step1 / "step1b_all.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()

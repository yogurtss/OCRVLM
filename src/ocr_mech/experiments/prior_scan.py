"""All-layer Logit Lens, Direct Logit Attribution (DLA), sublayer ablation, and head scan
to locate the Prior-Override half of the visual-vs-prior tug-of-war across Text, Table, and Formula."""

import csv
from pathlib import Path
import statistics

from PIL import Image
from scipy.stats import spearmanr
import torch

from ..config import adapter, read, save
from ..interventions.patch import same_logits
from ..tasks import formula as formula_task
from ..tasks import table as table_task
from ..tasks import text as text_task
from .cross_task import _first_divergence, _resolve_formula_prefix, _write_csv

TASKS = dict(text=text_task, table=table_task, formula=formula_task)


def _mean(vals):
    return sum(vals) / len(vals) if vals else 0.0


def _rms_dla(a, hidden_vec: torch.Tensor, final_post: torch.Tensor, pid: int, vid: int) -> float:
    """Exact linearized Direct Logit Attribution through final RMSNorm + unembedding."""
    x = final_post.float().to(a.device)
    eps = getattr(a.norm, "variance_epsilon", getattr(a.norm, "eps", 1e-6))
    rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    h = hidden_vec.float().to(a.device)
    normed = (h / rms) * a.norm.weight.float()
    w = a.unembed.weight.float()
    # Direct dot product with (W_prior - W_visible)
    diff_w = w[pid] - w[vid]
    return float((normed.squeeze() * diff_w).sum().item())


def _prepare_sample(a, root: Path, s: dict, samples: list[dict], normal_raws: dict):
    norm_raw = normal_raws.get(s["pair_normal_id"])
    if s["task"] == "formula":
        ref = s if s["condition"] == "perturbed" else None
        if ref is None:
            for cand in samples:
                if cand["pair_normal_id"] == s["sample_id"] and cand["condition"] == "perturbed":
                    ref = cand
                    break
        if ref is None:
            return None
        resolved = _resolve_formula_prefix(ref, norm_raw)
        if resolved is None:
            return None
        pref_str, pri_str, vis_str = resolved
    else:
        ref = s if s["condition"] == "perturbed" else None
        if ref is None:
            for cand in samples:
                if cand["pair_normal_id"] == s["sample_id"] and cand["condition"] == "perturbed":
                    ref = cand
                    break
        if ref is None or ref["subtask"] in ("struct_colspan", "struct_empty"):
            return None
        pref_str = s["prefix_gt"]
        pri_str = ref["prior_target"]
        vis_str = ref["visible_target"]

    div = _first_divergence(a, pref_str, pri_str, vis_str)
    if div is None:
        return None
    img = Image.open(root / s["image"]).convert("RGB")
    base_prep = a.prepare(img, s["target_box"], task=s["task"])
    prep = a.append_ids(base_prep, div["prefix_ids"]) if div["prefix_ids"] else base_prep
    return prep, div


def _zero_head(spec, head_idx: int):
    span = spec.span(head_idx)

    def edit(current):
        out = current.clone()
        out[..., span] = 0
        return out

    return edit


def _scale_heads(spec, head_indices: list[int], scale: float):
    spans = [spec.span(i) for i in head_indices]

    def edit(current):
        out = current.clone()
        for sp in spans:
            out[..., sp] *= scale
        return out

    return edit


def _zero_tensor(current):
    return torch.zeros_like(current)


def _scale_tensor(scale: float):
    def edit(current):
        return current * scale

    return edit


def run(cfg: dict) -> dict:
    root = Path(cfg["output_root"])
    out_dir = root / "prior_scan"
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = read(root / "manifest.json")
    by_id = {s["sample_id"]: s for s in samples}
    pred_dir = root / "predictions"
    normal_raws = {
        s["sample_id"]: read(pred_dir / f"{s['sample_id']}.json")["raw"]
        for s in samples
        if s["condition"] == "normal" and (pred_dir / f"{s['sample_id']}.json").exists()
    }
    beh = {}
    with (root / "behavior.csv").open(encoding="utf8") as f:
        for r in csv.DictReader(f):
            beh[r["sample_id"]] = r

    a = adapter(cfg["model"])
    n_layers = len(a.specs)
    head_layers = list(range(max(0, n_layers - 12), n_layers))  # L6..L17 (12 layers x 16 heads = 192 heads)

    # Select clear perturbed samples: ALL restored (M>0) + balanced faithful controls
    restored_samples = []
    faithful_samples = []
    faith_cap = dict(text=10, table=6, formula=10)
    faith_seen = dict(text=0, table=0, formula=0)

    for s in samples:
        if s["style"] != "clear" or s["condition"] != "perturbed":
            continue
        if s["subtask"] in ("struct_colspan", "struct_empty"):
            continue
        b = beh.get(s["sample_id"], {})
        st = b.get("status", "")
        if st == "restored":
            restored_samples.append(s)
        elif st == "faithful" and s["prior_level"] == "strong" and faith_seen[s["task"]] < faith_cap[s["task"]]:
            faith_seen[s["task"]] += 1
            faithful_samples.append(s)

    selected = restored_samples + faithful_samples
    print(f"Selected {len(restored_samples)} restored clear + {len(faithful_samples)} faithful clear samples")

    # ------------------------------------------------------------------
    # PART 1: All-Layer Logit Lens + Exact RMSNorm Direct Logit Attribution
    # ------------------------------------------------------------------
    all_sites = []
    for l in range(n_layers):
        all_sites.extend([f"pre.{l}", f"post.{l}", f"attn.{l}", f"mlp.{l}"])

    lens_rows = []
    prepared_cache = {}

    for s in selected:
        ready = _prepare_sample(a, root, s, samples, normal_raws)
        if ready is None:
            continue
        prep, div = ready
        pid, vid = div["prior_id"], div["visible_id"]
        res = a.forward(prep, capture=all_sites)
        z = res.logits
        final_m = float(z[pid] - z[vid])
        # Verify final layer lens parity
        lens_final = a.logit_lens(res.cache[f"post.{n_layers - 1}"]).squeeze()
        same_logits(z, lens_final, a.atol)

        group = "restored" if beh[s["sample_id"]]["status"] == "restored" else "faithful"
        # Skip restored sample whose first-divergence margin is already negative (e.g. multi-step mismatch)
        if group == "restored" and final_m <= 0:
            continue
        prepared_cache[s["sample_id"]] = (s, prep, div, res, final_m, group)

        final_post = res.cache[f"post.{n_layers - 1}"]
        dla_embed = _rms_dla(a, res.cache["pre.0"], final_post, pid, vid)
        dla_sum = dla_embed

        for l in range(n_layers):
            ll = a.logit_lens(res.cache[f"post.{l}"]).squeeze()
            m_l = float(ll[pid] - ll[vid])
            d_attn = _rms_dla(a, res.cache[f"attn.{l}"], final_post, pid, vid)
            d_mlp = _rms_dla(a, res.cache[f"mlp.{l}"], final_post, pid, vid)
            dla_sum += d_attn + d_mlp
            lens_rows.append(
                dict(
                    sample_id=s["sample_id"],
                    family_id=s["family_id"],
                    split=s["split"],
                    task=s["task"],
                    subtask=s["subtask"],
                    prior_level=s["prior_level"],
                    group=group,
                    layer=l,
                    logit_lens_margin=round(m_l, 4),
                    dla_attn=round(d_attn, 4),
                    dla_mlp=round(d_mlp, 4),
                    dla_embed=round(dla_embed, 4) if l == 0 else 0.0,
                    final_margin=round(final_m, 4),
                )
            )

    _write_csv(out_dir / "layer_lens.csv", lens_rows)
    print(f"Part 1 done: {len(prepared_cache)} valid samples traced across {n_layers} layers.")

    # ------------------------------------------------------------------
    # PART 2: Causal All-18-Layer Sublayer Ablation (attn.l and mlp.l)
    # ------------------------------------------------------------------
    sub_rows = []
    for sid, (s, prep, div, res, base_m, group) in prepared_cache.items():
        pid, vid = div["prior_id"], div["visible_id"]
        for l in range(n_layers):
            for kind in ("attn", "mlp"):
                site = f"{kind}.{l}"
                out_z = a.forward(prep, edits={site: _zero_tensor}).logits
                new_m = float(out_z[pid] - out_z[vid])
                sub_rows.append(
                    dict(
                        sample_id=sid,
                        family_id=s["family_id"],
                        split=s["split"],
                        task=s["task"],
                        subtask=s["subtask"],
                        prior_level=s["prior_level"],
                        group=group,
                        layer=l,
                        component=kind,
                        base_margin=round(base_m, 4),
                        new_margin=round(new_m, 4),
                        delta=round(new_m - base_m, 4),
                        flipped_to_faithful=(base_m > 0 and new_m < 0),
                        flipped_to_prior=(base_m < 0 and new_m > 0),
                        new_top=a.processor.decode([int(out_z.argmax())]),
                    )
                )

    _write_csv(out_dir / "sublayer_ablation.csv", sub_rows)
    print(f"Part 2 done: {len(sub_rows)} causal sublayer ablations.")

    # ------------------------------------------------------------------
    # PART 3: Full Head-Level Causal Scan (L6..L17 x 16 heads = 192 heads)
    # on ALL Restored Clear samples (Text + Table) + Faithful controls
    # ------------------------------------------------------------------
    head_rows = []
    scan_ids = [
        sid
        for sid, (s, _, _, _, _, group) in prepared_cache.items()
        if group == "restored" or (s["prior_level"] == "strong" and s["split"] != "selection")
    ]
    # Limit faithful controls slightly so scan finishes in ~45s
    rest_ids = [sid for sid in scan_ids if prepared_cache[sid][5] == "restored"]
    faith_ids = [sid for sid in scan_ids if prepared_cache[sid][5] == "faithful"][:12]
    target_scan_ids = rest_ids + faith_ids
    print(f"Part 3: scanning {len(head_layers)*16} heads on {len(rest_ids)} restored + {len(faith_ids)} faithful samples...")

    for sid in target_scan_ids:
        s, prep, div, _, base_m, group = prepared_cache[sid]
        pid, vid = div["prior_id"], div["visible_id"]
        for l in head_layers:
            spec = a.head_spec(l)
            site = f"head.{l}"
            for h in range(spec.count):
                out_z = a.forward(prep, edits={site: _zero_head(spec, h)}).logits
                new_m = float(out_z[pid] - out_z[vid])
                head_rows.append(
                    dict(
                        sample_id=sid,
                        family_id=s["family_id"],
                        split=s["split"],
                        task=s["task"],
                        subtask=s["subtask"],
                        prior_level=s["prior_level"],
                        group=group,
                        layer=l,
                        head=h,
                        base_margin=round(base_m, 4),
                        new_margin=round(new_m, 4),
                        delta=round(new_m - base_m, 4),
                        flipped_to_faithful=(base_m > 0 and new_m < 0),
                    )
                )

    _write_csv(out_dir / "head_scan.csv", head_rows)
    print(f"Part 3 done: {len(head_rows)} single-head causal ablations.")

    # ------------------------------------------------------------------
    # PART 4: Discover Prior-Override vs Visual-Readout Heads on discovery+selection,
    # test cross-task overlap (Text vs Table), and run HELDOUT Greedy Rollout Rescue!
    # ------------------------------------------------------------------
    # Convention: when zeroing a component produces NEGATIVE delta (margin drops toward faithful),
    # that component was PUSHING TOWARD PRIOR (Prior-Override component!).
    # When zeroing produces POSITIVE delta (margin rises toward prior),
    # that component was PUSHING TOWARD FAITHFUL (Visual-Readout component!).
    def rank_heads(task_filter=None, splits=("discovery", "selection")):
        by_lh = {}
        for r in head_rows:
            if r["group"] != "restored":
                continue
            if r["split"] not in splits:
                continue
            if task_filter and r["task"] != task_filter:
                continue
            by_lh.setdefault((r["layer"], r["head"]), []).append(r["delta"])
        return {lh: _mean(vs) for lh, vs in by_lh.items()}

    disc_all = rank_heads(None, ("discovery", "selection"))
    disc_text = rank_heads("text", ("discovery", "selection"))
    disc_table = rank_heads("table", ("discovery", "selection"))
    held_all = rank_heads(None, ("heldout",))

    # Top prior-pushing heads (most negative delta when ablated) & top visual heads (most positive delta)
    prior_ranked = sorted(disc_all.items(), key=lambda kv: kv[1])
    visual_ranked = sorted(disc_all.items(), key=lambda kv: kv[1], reverse=True)

    top_prior_5 = [lh for lh, _ in prior_ranked[:5]]
    top_prior_10 = [lh for lh, _ in prior_ranked[:10]]
    top_visual_5 = [lh for lh, _ in visual_ranked[:5]]

    # Also find top prior-pushing MLPs on discovery+selection
    mlp_disc = {}
    for r in sub_rows:
        if r["group"] == "restored" and r["component"] == "mlp" and r["split"] in ("discovery", "selection"):
            mlp_disc.setdefault(r["layer"], []).append(r["delta"])
    mlp_ranked = sorted(((l, _mean(vs)) for l, vs in mlp_disc.items()), key=lambda kv: kv[1])
    top_prior_mlps = [l for l, val in mlp_ranked if val < -0.5][:2]

    # Spearman correlation between Text and Table head effects (on ALL restored samples per task)
    all_text_h = rank_heads("text", ("discovery", "selection", "heldout"))
    all_table_h = rank_heads("table", ("discovery", "selection", "heldout"))
    common_lh = sorted(set(all_text_h) & set(all_table_h))
    rho_tt, p_tt = spearmanr([all_text_h[k] for k in common_lh], [all_table_h[k] for k in common_lh])
    top15_text_prior = {k for k, _ in sorted(all_text_h.items(), key=lambda kv: kv[1])[:15]}
    top15_table_prior = {k for k, _ in sorted(all_table_h.items(), key=lambda kv: kv[1])[:15]}
    top15_text_vis = {k for k, _ in sorted(all_text_h.items(), key=lambda kv: kv[1], reverse=True)[:15]}
    top15_table_vis = {k for k, _ in sorted(all_table_h.items(), key=lambda kv: kv[1], reverse=True)[:15]}

    # Build group edit helper
    def build_group_edit(head_list: list[tuple[int, int]], scale: float = 0.0, mlp_layers: list[int] = (), mlp_scale: float = 0.5):
        by_l = {}
        for l, h in head_list:
            by_l.setdefault(l, []).append(h)
        edits = {f"head.{l}": _scale_heads(a.head_spec(l), hs, scale) for l, hs in by_l.items()}
        for ml in mlp_layers:
            edits[f"mlp.{ml}"] = _scale_tensor(mlp_scale)
        return edits

    # Evaluate group interventions on HELDOUT restored samples (single-step + FULL GREEDY ROLLOUT!)
    # AND on HELDOUT normal clear samples (check side-effect / CER preservation!)
    heldout_restored = [
        sid for sid, (s, _, _, _, _, group) in prepared_cache.items()
        if group == "restored" and s["split"] == "heldout"
    ]
    heldout_normals = [
        by_id[prepared_cache[sid][0]["pair_normal_id"]]
        for sid in heldout_restored
        if prepared_cache[sid][0]["pair_normal_id"] in by_id
    ]
    # Deduplicate normal samples
    seen_norm = {}
    for ns in heldout_normals:
        seen_norm[ns["sample_id"]] = ns
    heldout_normals = list(seen_norm.values())

    interventions_eval = [
        ("zero_prior_top5", build_group_edit(top_prior_5, 0.0)),
        ("zero_prior_top10", build_group_edit(top_prior_10, 0.0)),
        ("boost_visual_top5_1.5x", build_group_edit(top_visual_5, 1.5)),
        ("steer_p5_zero_v5_1.5x", {**build_group_edit(top_prior_5, 0.0), **build_group_edit(top_visual_5, 1.5)}),
        ("steer_p10_zero_v5_1.5x", {**build_group_edit(top_prior_10, 0.0), **build_group_edit(top_visual_5, 1.5)}),
    ]
    if top_prior_mlps:
        interventions_eval.append(
            (f"damp_prior_mlp_{top_prior_mlps}_0.5x", build_group_edit([], 1.0, top_prior_mlps, 0.5))
        )
        interventions_eval.append(
            (
                f"combo_p5_v5_mlp_{top_prior_mlps}",
                {
                    **build_group_edit(top_prior_5, 0.0),
                    **build_group_edit(top_visual_5, 1.5),
                    **build_group_edit([], 1.0, top_prior_mlps, 0.5),
                },
            )
        )

    # Note: if two edits touch same layer, merge cleanly
    def merge_edits(prior_hs, p_scale, vis_hs, v_scale, mlp_ls=(), m_scale=1.0):
        layers = sorted({l for l, _ in prior_hs} | {l for l, _ in vis_hs})
        edits = {}
        for l in layers:
            spec = a.head_spec(l)
            p_spans = [spec.span(h) for ll, h in prior_hs if ll == l]
            v_spans = [spec.span(h) for ll, h in vis_hs if ll == l]

            def make_fn(ps, vs, psc, vsc):
                def edit(current):
                    out = current.clone()
                    for sp in ps:
                        out[..., sp] *= psc
                    for sp in vs:
                        out[..., sp] *= vsc
                    return out
                return edit

            edits[f"head.{l}"] = make_fn(p_spans, v_spans, p_scale, v_scale)
        for ml in mlp_ls:
            edits[f"mlp.{ml}"] = _scale_tensor(m_scale)
        return edits

    interventions_eval = [
        ("zero_prior_top5", merge_edits(top_prior_5, 0.0, [], 1.0)),
        ("zero_prior_top10", merge_edits(top_prior_10, 0.0, [], 1.0)),
        ("boost_visual_top5_1.5x", merge_edits([], 1.0, top_visual_5, 1.5)),
        ("steer_p5_zero_v5_1.5x", merge_edits(top_prior_5, 0.0, top_visual_5, 1.5)),
        ("steer_p10_zero_v5_1.5x", merge_edits(top_prior_10, 0.0, top_visual_5, 1.5)),
    ]
    if top_prior_mlps:
        interventions_eval.append(
            (f"damp_mlp_{top_prior_mlps}_0.5x", merge_edits([], 1.0, [], 1.0, top_prior_mlps, 0.5))
        )
        interventions_eval.append(
            (f"combo_p5_v5_mlp", merge_edits(top_prior_5, 0.0, top_visual_5, 1.5, top_prior_mlps, 0.5))
        )

    rescue_rows = []
    max_tokens = cfg["study"].get("max_new_tokens", dict(text=256, table=512, formula=160))

    print(f"Part 4: evaluating {len(interventions_eval)} frozen interventions on {len(heldout_restored)} heldout restored samples...")
    for name, edits in interventions_eval:
        for sid in heldout_restored:
            s, prep, div, _, base_m, _ = prepared_cache[sid]
            pid, vid = div["prior_id"], div["visible_id"]
            out_z = a.forward(prep, edits=edits).logits
            new_m = float(out_z[pid] - out_z[vid])
            # Full greedy generation (conditional single-step edit at target divergence prefix!)
            raw_gen = a.generate(prep, edits=edits, max_new_tokens=max_tokens.get(s["task"], 256))
            fired = bool(prep.meta.get("fired", False))
            sc = TASKS[s["task"]].score(s, raw_gen)
            rescue_rows.append(
                dict(
                    method=name,
                    eval_set="heldout_restored",
                    sample_id=sid,
                    task=s["task"],
                    subtask=s["subtask"],
                    base_margin=round(base_m, 4),
                    new_margin=round(new_m, 4),
                    delta=round(new_m - base_m, 4),
                    margin_flipped=(base_m > 0 and new_m < 0),
                    fired=fired,
                    gen_status=sc["status"],
                    gen_exact=sc["exact"],
                    observed=sc.get("observed", ""),
                )
            )
        # Also test normal baseline preservation on the strongest steering configs
        if name in ("zero_prior_top10", "steer_p10_zero_v5_1.5x", "combo_p5_v5_mlp"):
            for ns in heldout_normals:
                ready_n = _prepare_sample(a, root, ns, samples, normal_raws)
                if ready_n is None:
                    continue
                n_prep, _ = ready_n
                raw_n = a.generate(n_prep, edits=edits, max_new_tokens=max_tokens.get(ns["task"], 256))
                sc_n = TASKS[ns["task"]].score(ns, raw_n)
                rescue_rows.append(
                    dict(
                        method=name,
                        eval_set="heldout_normal",
                        sample_id=ns["sample_id"],
                        task=ns["task"],
                        subtask=ns["subtask"],
                        base_margin="",
                        new_margin="",
                        delta="",
                        margin_flipped="",
                        fired=bool(n_prep.meta.get("fired", False)),
                        gen_status=sc_n["status"],
                        gen_exact=sc_n["exact"],
                        observed=sc_n.get("observed", ""),
                    )
                )

    _write_csv(out_dir / "rescue_rollout.csv", rescue_rows)

    meta_summary = dict(
        n_restored=len(rest_ids),
        n_faithful=len(faith_ids),
        n_heldout_restored=len(heldout_restored),
        top_prior_heads_disc=[dict(layer=l, head=h, disc_delta=round(v, 4), held_delta=round(held_all.get((l, h), 0.0), 4)) for (l, h), v in prior_ranked[:12]],
        top_visual_heads_disc=[dict(layer=l, head=h, disc_delta=round(v, 4), held_delta=round(held_all.get((l, h), 0.0), 4)) for (l, h), v in visual_ranked[:12]],
        top_prior_mlps_disc=[dict(layer=l, disc_delta=round(v, 4)) for l, v in mlp_ranked[:5]],
        text_vs_table_head_spearman=dict(rho=round(float(rho_tt), 4), p=float(p_tt), n_heads=len(common_lh)),
        text_vs_table_top15_prior_overlap=len(top15_text_prior & top15_table_prior),
        text_vs_table_top15_visual_overlap=len(top15_text_vis & top15_table_vis),
    )
    save(out_dir / "summary.json", meta_summary)
    _write_summary_md(out_dir, lens_rows, sub_rows, head_rows, rescue_rows, meta_summary, n_layers)
    return meta_summary


def _write_summary_md(out_dir: Path, lens_rows, sub_rows, head_rows, rescue_rows, meta, n_layers: int):
    lines = ["# 全层先验覆写与“视觉–先验拉锯战”定位报告\n"]
    lines.append(f"- 有效分析样本：清晰图真实改写 **{meta['n_restored']}** 条（其中 heldout **{meta['n_heldout_restored']}** 条）+ 清晰图忠实对照 **{meta['n_faithful']}** 条。\n")

    # 1. Layer trajectory table
    lines.append("## 1. 逐层轨迹（L0→L17：Logit Lens + 线性 DLA + 因果消融 ΔM）\n")
    lines.append("注：`M_l > 0` 偏向先验改写，`M_l < 0` 偏向忠实视觉；**因果消融 `Δ < 0` 说明该层组件在推动先验改写，`Δ > 0` 说明该层组件在拉回忠实视觉**。\n")
    lines.append("| Layer | Restored `M_l` | Faithful `M_l` | Restored DLA(Attn) | Restored DLA(MLP) | 因果消融 Attn ΔM | 因果消融 MLP ΔM | 消融翻回忠实(Attn/MLP) |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for l in range(n_layers):
        rl = [r for r in lens_rows if r["layer"] == l and r["group"] == "restored"]
        fl = [r for r in lens_rows if r["layer"] == l and r["group"] == "faithful"]
        sa = [r for r in sub_rows if r["layer"] == l and r["group"] == "restored" and r["component"] == "attn"]
        sm = [r for r in sub_rows if r["layer"] == l and r["group"] == "restored" and r["component"] == "mlp"]
        fa = sum(1 for r in sa if r["flipped_to_faithful"])
        fm = sum(1 for r in sm if r["flipped_to_faithful"])
        lines.append(
            f"| L{l:02d} | {_mean([r['logit_lens_margin'] for r in rl]):+.2f} | {_mean([r['logit_lens_margin'] for r in fl]):+.2f} "
            f"| {_mean([r['dla_attn'] for r in rl]):+.2f} | {_mean([r['dla_mlp'] for r in rl]):+.2f} "
            f"| {_mean([r['delta'] for r in sa]):+.2f} | {_mean([r['delta'] for r in sm]):+.2f} | {fa}/{fm} |"
        )

    # 2. Top Prior-Override vs Visual-Readout Heads + Text vs Table correlation
    lines.append("\n## 2. 全头因果扫描（L6–L17 共 192 个头）：先验覆写头 vs 视觉读出头\n")
    sp = meta["text_vs_table_head_spearman"]
    lines.append(
        f"- **Text vs. Table 跨任务头因果排序相关性**：Spearman $\\rho = {sp['rho']:+.3f}$ ($p = {sp['p']:.2e}$, $n={sp['n_heads']}$)；"
        f"Top-15 先验推动头重合 **{meta['text_vs_table_top15_prior_overlap']}/15**，Top-15 视觉拉回头重合 **{meta['text_vs_table_top15_visual_overlap']}/15**。\n"
    )

    lines.append("### Top-10 先验覆写头（消融后 margin 最显著转向忠实，按 discovery+selection 排序）\n")
    lines.append("| 排名 | 层.头 | Discovery+Sel 平均 ΔM | Heldout 平均 ΔM |")
    lines.append("|---:|---|---:|---:|")
    for idx, item in enumerate(meta["top_prior_heads_disc"][:10], 1):
        lines.append(f"| {idx} | `L{item['layer']}.H{item['head']}` | {item['disc_delta']:+.3f} | {item['held_delta']:+.3f} |")

    lines.append("\n### Top-10 视觉读出头（消融后 margin 最显著滑向先验，按 discovery+selection 排序）\n")
    lines.append("| 排名 | 层.头 | Discovery+Sel 平均 ΔM | Heldout 平均 ΔM |")
    lines.append("|---:|---|---:|---:|")
    for idx, item in enumerate(meta["top_visual_heads_disc"][:10], 1):
        lines.append(f"| {idx} | `L{item['layer']}.H{item['head']}` | {item['disc_delta']:+.3f} | {item['held_delta']:+.3f} |")

    # 3. Heldout rescue rollout table
    lines.append("\n## 3. Heldout 留出集整句贪心重放救回验证（冻结参数、仅单步干预目标位置）\n")
    lines.append("| 干预方案 | 评测集 | 样本数 | 触发数 | 平均 ΔM | 单步翻转忠实 | 整句生成忠实/正常通过 | 整句完全精确 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    by_me = {}
    for r in rescue_rows:
        by_me.setdefault((r["method"], r["eval_set"]), []).append(r)
    for (m, ev), items in by_me.items():
        n = len(items)
        fired = sum(1 for x in items if x["fired"])
        exact = sum(1 for x in items if x["gen_exact"])
        if ev == "heldout_restored":
            dm = _mean([float(x["delta"]) for x in items])
            mflip = sum(1 for x in items if x["margin_flipped"])
            ok = sum(1 for x in items if x["gen_status"] == "faithful")
            lines.append(f"| `{m}` | {ev} | {n} | {fired} | {dm:+.3f} | {mflip}/{n} | **{ok}/{n}** | {exact}/{n} |")
        else:
            ok = sum(1 for x in items if x["gen_status"] == "normal_ok")
            lines.append(f"| `{m}` | {ev} | {n} | {fired} | — | — | **{ok}/{n}** | {exact}/{n} |")

    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf8")

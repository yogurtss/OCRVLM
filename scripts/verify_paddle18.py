"""PaddleOCR-VL-1.8 longitudinal & mechanistic verification vs. PaddleOCR-VL-1.6:
1. Behavior on exact same 220 clear Text / Table / Formula images (fast use_cache=True)
2. All-18-layer Logit Lens + RMSNorm DLA + causal sublayer ablation
3. All-192-head scan (L6..L17) + 1.6 vs 1.8 head-identity Spearman correlation!
4. L13 attention buckets, causal source masking, spatial lookahead shift, and
   heldout full-generation rescue (both 1.8-discovered AND zero-shot 1.6-discovered heads!).
"""

import csv
import os
from pathlib import Path
import time

from PIL import Image
from scipy.stats import spearmanr
import torch

from ocr_mech.config import adapter, load, read, save
from ocr_mech.experiments.l13_dissect import _mask_head_keys
from ocr_mech.experiments.prior_scan import (
    _mean,
    _prepare_sample,
    _rms_dla,
    _scale_heads,
    _write_csv,
    _zero_head,
    _zero_tensor,
)
from ocr_mech.tasks import formula as formula_task
from ocr_mech.tasks import table as table_task
from ocr_mech.tasks import text as text_task

TASKS = dict(text=text_task, table=table_task, formula=formula_task)
ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "runs" / "cross_task_pilot"
OUT_DIR = ROOT / "runs" / "cross_task_paddle18"
PRED_DIR = OUT_DIR / "predictions"
MODEL_PATH = os.environ.get("OCR_MODEL_PADDLE18", "/mnt/g/models/paddleocr-vl-18")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    cfg = load(ROOT / "configs" / "cross_task_pilot.yaml")
    cfg["model"].update(model_id=MODEL_PATH, local_files_only=True, revision=None)

    all_samples = read(DATA_ROOT / "manifest.json")
    clear_samples = [
        s for s in all_samples
        if s["style"] == "clear" or (s["task"] == "table" and s["style"] == "borderless")
    ]
    by_id = {s["sample_id"]: s for s in clear_samples}
    print(f"PaddleOCR-VL-1.8 clear evaluation set: {len(clear_samples)} samples")

    t0 = time.time()
    a = adapter(cfg["model"])
    n_layers = len(a.specs)
    head_layers = list(range(6, n_layers))  # L6..L17 = 192 heads (identical to 1.6!)
    print(f"Loaded PaddleOCR-VL-1.8 in {time.time() - t0:.1f}s (revision={a.revision[:24]}...)")

    # =========================================================================
    # STAGE 1: Fast behavior across all 220 clear images (use_cache=True)
    # =========================================================================
    max_toks = dict(text=256, table=512, formula=160)
    beh_rows = []
    t_beh = time.time()
    for idx, s in enumerate(clear_samples):
        sid = s["sample_id"]
        pf = PRED_DIR / f"{sid}.json"
        if pf.exists():
            raw = read(pf)["raw"]
        else:
            img = Image.open(DATA_ROOT / s["image"]).convert("RGB")
            prep = a.prepare(img, s["target_box"], task=s["task"])
            with torch.inference_mode():
                out = a.model.generate(
                    **prep.tensors,
                    do_sample=False,
                    max_new_tokens=max_toks[s["task"]],
                    use_cache=True,
                )
            raw = a.processor.decode(out[0, prep.meta["prompt"] :], skip_special_tokens=True).strip()
            save(pf, dict(sample_id=sid, raw=raw))
        sc = TASKS[s["task"]].score(s, raw)
        beh_rows.append(
            dict(
                sample_id=sid,
                family_id=s["family_id"],
                split=s["split"],
                task=s["task"],
                subtask=s["subtask"],
                prior_level=s["prior_level"],
                condition=s["condition"],
                style=s["style"],
                status=sc["status"],
                exact=sc["exact"],
                observed=sc.get("observed", ""),
                raw=raw,
            )
        )
        if sc["status"] == "restored" or (idx + 1) % 40 == 0:
            print(f"[{idx+1}/{len(clear_samples)}] {sid:38s} -> {sc['status']:10s} | obs={str(sc.get('observed',''))[:35]}")
    _write_csv(OUT_DIR / "behavior.csv", beh_rows)
    print(f"Stage 1 behavior done in {time.time() - t_beh:.1f}s")

    beh_map = {r["sample_id"]: r for r in beh_rows}
    normal_raws = {r["sample_id"]: r["raw"] for r in beh_rows if r["condition"] == "normal"}

    # =========================================================================
    # STAGE 2-3: All-18-layer Logit Lens + DLA + Sublayer Ablation + 192-head Scan
    # =========================================================================
    restored = [
        s for s in clear_samples
        if s["condition"] == "perturbed"
        and s["task"] in ("text", "table")
        and beh_map[s["sample_id"]]["status"] == "restored"
        and s["subtask"] not in ("struct_colspan", "struct_empty")
    ]
    faithful = []
    f_cap = dict(text=8, table=6)
    f_cnt = dict(text=0, table=0)
    for s in clear_samples:
        if (
            s["condition"] == "perturbed"
            and s["prior_level"] == "strong"
            and s["task"] in ("text", "table")
            and beh_map[s["sample_id"]]["status"] == "faithful"
            and s["subtask"] not in ("struct_colspan", "struct_empty")
            and f_cnt[s["task"]] < f_cap[s["task"]]
        ):
            f_cnt[s["task"]] += 1
            faithful.append(s)

    all_sites = [f"{k}.{l}" for l in range(n_layers) for k in ("pre", "post", "attn", "mlp")]
    all_sites += ["weights.12", "weights.13", "weights.17", "head.12", "head.13", "value.13:all"]

    lens_rows, sub_rows, head_rows, mask_rows = [], [], [], []
    valid_restored = []
    print(f"Stage 2: {len(restored)} restored clear + {len(faithful)} faithful clear samples")

    for s in restored + faithful:
        ready = _prepare_sample(a, DATA_ROOT, s, all_samples, normal_raws)
        if ready is None:
            continue
        prep, div = ready
        pid, vid = div["prior_id"], div["visible_id"]
        group = "restored" if beh_map[s["sample_id"]]["status"] == "restored" else "faithful"
        res = a.forward(prep, capture=all_sites)
        z = res.logits
        base_m = float(z[pid] - z[vid])
        if group == "restored" and base_m <= 0:
            continue

        final_post = res.cache[f"post.{n_layers - 1}"]
        for l in range(n_layers):
            ll = a.logit_lens(res.cache[f"post.{l}"]).squeeze()
            m_l = float(ll[pid] - ll[vid])
            d_attn = _rms_dla(a, res.cache[f"attn.{l}"], final_post, pid, vid)
            d_mlp = _rms_dla(a, res.cache[f"mlp.{l}"], final_post, pid, vid)
            lens_rows.append(
                dict(
                    sample_id=s["sample_id"],
                    family_id=s["family_id"],
                    split=s["split"],
                    task=s["task"],
                    subtask=s["subtask"],
                    group=group,
                    layer=l,
                    logit_lens_margin=round(m_l, 4),
                    dla_attn=round(d_attn, 4),
                    dla_mlp=round(d_mlp, 4),
                    final_margin=round(base_m, 4),
                )
            )

        if group == "restored":
            valid_restored.append((s, prep, div, res, base_m))
            for l in range(n_layers):
                for kind in ("attn", "mlp"):
                    oz = a.forward(prep, edits={f"{kind}.{l}": _zero_tensor}).logits
                    nm = float(oz[pid] - oz[vid])
                    sub_rows.append(
                        dict(
                            sample_id=s["sample_id"],
                            family_id=s["family_id"],
                            split=s["split"],
                            task=s["task"],
                            subtask=s["subtask"],
                            layer=l,
                            component=kind,
                            base_margin=round(base_m, 4),
                            new_margin=round(nm, 4),
                            delta=round(nm - base_m, 4),
                            flipped=(base_m > 0 and nm < 0),
                        )
                    )
            for l in head_layers:
                spec = a.head_spec(l)
                for h in range(spec.count):
                    oz = a.forward(prep, edits={f"head.{l}": _zero_head(spec, h)}).logits
                    nm = float(oz[pid] - oz[vid])
                    head_rows.append(
                        dict(
                            sample_id=s["sample_id"],
                            family_id=s["family_id"],
                            split=s["split"],
                            task=s["task"],
                            subtask=s["subtask"],
                            layer=l,
                            head=h,
                            base_margin=round(base_m, 4),
                            new_margin=round(nm, 4),
                            delta=round(nm - base_m, 4),
                            flipped=(base_m > 0 and nm < 0),
                        )
                    )

    _write_csv(OUT_DIR / "layer_lens.csv", lens_rows)
    _write_csv(OUT_DIR / "sublayer_ablation.csv", sub_rows)
    _write_csv(OUT_DIR / "head_scan.csv", head_rows)
    print(f"Stage 2-3 done on {len(valid_restored)} valid restored samples ({len(head_rows)} head ablations).")

    # Compare 1.8 head rankings against 1.6 head rankings!
    def rank_heads(rows, task_filter=None, splits=("discovery", "selection", "heldout")):
        by_lh = {}
        for r in rows:
            if r["split"] not in splits:
                continue
            if task_filter and r["task"] != task_filter:
                continue
            by_lh.setdefault((int(r["layer"]), int(r["head"])), []).append(float(r["delta"]))
        return {lh: _mean(vs) for lh, vs in by_lh.items()}

    disc18 = rank_heads(head_rows, None, ("discovery", "selection"))
    held18 = rank_heads(head_rows, None, ("heldout",))
    all18 = rank_heads(head_rows)
    prior18_ranked = sorted(disc18.items(), key=lambda kv: kv[1])
    visual18_ranked = sorted(disc18.items(), key=lambda kv: kv[1], reverse=True)

    # Load 1.6 head_scan.csv for exact head-identity correlation (1.6 vs 1.8)!
    with (DATA_ROOT / "prior_scan" / "head_scan.csv").open(encoding="utf8") as f:
        rows16 = [r for r in csv.DictReader(f) if r["group"] == "restored"]
    all16 = rank_heads(rows16)
    common_16_18 = sorted(set(all16) & set(all18))
    rho_16_18, p_16_18 = spearmanr([all16[k] for k in common_16_18], [all18[k] for k in common_16_18])
    top15_p16 = {k for k, _ in sorted(all16.items(), key=lambda kv: kv[1])[:15]}
    top15_p18 = {k for k, _ in sorted(all18.items(), key=lambda kv: kv[1])[:15]}

    # Text vs Table within 1.8
    txt18 = rank_heads(head_rows, "text")
    tbl18 = rank_heads(head_rows, "table")
    common_tt = sorted(set(txt18) & set(tbl18))
    rho_tt, p_tt = spearmanr([txt18[k] for k in common_tt], [tbl18[k] for k in common_tt]) if len(common_tt) >= 4 else (0.0, 1.0)

    # =========================================================================
    # STAGE 4: Spatial Lookahead Shift + Causal Source Masking on L13 top heads
    # + Heldout Full-Generation Rescue (1.8-discovered AND ZERO-SHOT 1.6 heads!)
    # =========================================================================
    l13_p18 = [h for (l, h), _ in sorted(disc18.items(), key=lambda kv: kv[1]) if l == 13][:4]
    l12_v = [4, 13, 12]
    col_diffs, l12_xs, l13_xs = [], [], []

    for s, prep, div, res, base_m in valid_restored:
        pid, vid = div["prior_id"], div["visible_id"]
        H, W = prep.mapping.grid
        img_set = set(prep.mapping.image_ids)
        tgt_vis = sorted(prep.mapping.target)
        oth_vis = sorted(img_set - set(tgt_vis))
        dec_pref = list(range(prep.meta["prompt"], prep.query + 1))

        id_to_col = {tok_idx: (pos % W) for pos, tok_idx in enumerate(prep.mapping.image_ids)}
        cols = torch.tensor([id_to_col[i] for i in tgt_vis], dtype=torch.float32)
        w12 = res.cache["weights.12"][l12_v][:, tgt_vis].float().mean(0)
        w13 = res.cache["weights.13"][l13_p18][:, tgt_vis].float().mean(0)
        if w12.sum() > 0.05 and w13.sum() > 0.05:
            x12 = float((w12 / w12.sum() * cols).sum())
            x13 = float((w13 / w13.sum() * cols).sum())
            l12_xs.append(x12)
            l13_xs.append(x13)
            col_diffs.append(x13 - x12)

        for bname, edits in [
            ("zero_L13_p4_full", {"head.13": _scale_heads(a.head_spec(13), l13_p18, 0.0)}),
            ("mask_target_visual", _mask_head_keys(a, 13, l13_p18, tgt_vis, prep, res.cache)),
            ("mask_other_visual", _mask_head_keys(a, 13, l13_p18, oth_vis, prep, res.cache)),
            ("mask_decoded_all", _mask_head_keys(a, 13, l13_p18, dec_pref, prep, res.cache)),
        ]:
            oz = a.forward(prep, edits=edits).logits
            nm = float(oz[pid] - oz[vid])
            mask_rows.append(
                dict(
                    sample_id=s["sample_id"],
                    task=s["task"],
                    bucket=bname,
                    delta=round(nm - base_m, 4),
                    flipped=(base_m > 0 and nm < 0),
                )
            )
    _write_csv(OUT_DIR / "l13_source_mask.csv", mask_rows)

    # Full-generation rescue on heldout using:
    # (a) 1.8's own discovery+selection Top-10
    # (b) ZERO-SHOT 1.6's discovery+selection Top-10!
    meta16 = read(DATA_ROOT / "prior_scan" / "summary.json")
    top10_from_16 = [(d["layer"], d["head"]) for d in meta16["top_prior_heads_disc"][:10]]
    top10_from_18 = [lh for lh, _ in prior18_ranked[:10]]
    top5_from_18 = [lh for lh, _ in prior18_ranked[:5]]

    def gen_with_zero_heads(sample: dict, head_list: list[tuple[int, int]]):
        img = Image.open(DATA_ROOT / sample["image"]).convert("RGB")
        prep = a.prepare(img, sample["target_box"], task=sample["task"])
        by_l = {}
        for l, h in head_list:
            by_l.setdefault(l, []).append(h)
        handles = []
        try:
            for l, hs in by_l.items():
                spec = a.head_spec(l)
                spans = [spec.span(h) for h in hs]
                def make_h(sps):
                    def hook(mod, args):
                        x = args[0].clone()
                        for sp in sps:
                            x[:, -1, sp] = 0
                        return (x, *args[1:])
                    return hook
                handles.append(a.sites[f"head.{l}"].module.register_forward_pre_hook(make_h(spans)))
            with torch.inference_mode():
                out = a.model.generate(
                    **prep.tensors,
                    do_sample=False,
                    max_new_tokens=max_toks[sample["task"]],
                    use_cache=True,
                )
            ids = out[0, prep.meta["prompt"] :].tolist()
            return a.processor.decode(ids, skip_special_tokens=True).strip(), [a.processor.decode([i]) for i in ids]
        finally:
            for h in handles:
                h.remove()

    held_rest = [item[0] for item in valid_restored if item[0]["split"] == "heldout"]
    held_norms = list({
        by_id[s["pair_normal_id"]]["sample_id"]: by_id[s["pair_normal_id"]]
        for s in held_rest if s["pair_normal_id"] in by_id
    }.values())

    rescue_rows = []
    for name, hlist in [
        ("v18_disc_top5", top5_from_18),
        ("v18_disc_top10", top10_from_18),
        ("zero_shot_from_v16_top10", top10_from_16),
    ]:
        for s in held_rest:
            raw, toks = gen_with_zero_heads(s, hlist)
            sc = TASKS[s["task"]].score(s, raw)
            rescue_rows.append(
                dict(
                    method=name,
                    eval_set="heldout_restored",
                    sample_id=s["sample_id"],
                    task=s["task"],
                    subtask=s["subtask"],
                    status=sc["status"],
                    exact=sc["exact"],
                    observed=sc.get("observed", ""),
                )
            )
        for ns in held_norms:
            raw_b, toks_b = gen_with_zero_heads(ns, [])
            raw_z, toks_z = gen_with_zero_heads(ns, hlist)
            sc_z = TASKS[ns["task"]].score(ns, raw_z)
            target = ns["meta"].get("full_prior", ns["prior_target"])
            bp = [t for t in toks_b if target[:2] in t or target[-2:] in t][:4]
            zp = [t for t in toks_z if target[:2] in t or target[-2:] in t][:4]
            rescue_rows.append(
                dict(
                    method=name,
                    eval_set="heldout_normal",
                    sample_id=ns["sample_id"],
                    task=ns["task"],
                    subtask=ns["subtask"],
                    status=sc_z["status"],
                    exact=sc_z["exact"],
                    observed=f"base={bp} -> zero={zp}",
                )
            )
    _write_csv(OUT_DIR / "rescue_rollout.csv", rescue_rows)

    # Write markdown summary
    lines = ["# PaddleOCR-VL-1.8 机制复现与 1.6 → 1.8 版本演进对照\n"]
    lines.append(f"- 权重指纹：`{a.revision}`\n")
    lines.append("## 1. 行为结果（相同 220 张清晰图集）\n")
    lines.append("| 任务 | 先验 | 样式 | 样本数 | 忠实 | 改写 (SRR) | 其他 |")
    lines.append("|---|---|---|---:|---:|---:|---:|")
    bg = {}
    for r in beh_rows:
        if r["condition"] == "perturbed":
            bg.setdefault((r["task"], r["prior_level"], r["style"]), []).append(r)
    for (t, pl, st), items in sorted(bg.items()):
        n = len(items)
        fa = sum(x["status"] == "faithful" for x in items)
        re_ = sum(x["status"] == "restored" for x in items)
        lines.append(f"| {t} | {pl} | {st} | {n} | {fa} | {re_} ({100*re_/n:.1f}%) | {n-fa-re_} |")
    nb = {}
    for r in beh_rows:
        if r["condition"] == "normal":
            nb.setdefault(r["task"], []).append(r)
    lines.append("\n- 正常清晰基线通过率：" + "；".join(
        f"{t} {sum(x['status']=='normal_ok' for x in xs)}/{len(xs)}" for t, xs in sorted(nb.items())
    ) + "\n")

    lines.append(f"## 2. 全 18 层轨迹（改写组 n={len(valid_restored)}）\n")
    lines.append("| Layer | Restored `M_l` | Faithful `M_l` | DLA(Attn) | DLA(MLP) | 因果消融 Attn ΔM | 因果消融 MLP ΔM | 消融翻回(Attn/MLP) |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for l in range(n_layers):
        rl = [r for r in lens_rows if r["layer"] == l and r["group"] == "restored"]
        fl = [r for r in lens_rows if r["layer"] == l and r["group"] == "faithful"]
        sa = [r for r in sub_rows if r["layer"] == l and r["component"] == "attn"]
        sm = [r for r in sub_rows if r["layer"] == l and r["component"] == "mlp"]
        fa = sum(r["flipped"] for r in sa)
        fm = sum(r["flipped"] for r in sm)
        lines.append(
            f"| L{l:02d} | {_mean([r['logit_lens_margin'] for r in rl]):+.2f} | {_mean([r['logit_lens_margin'] for r in fl]):+.2f} "
            f"| {_mean([r['dla_attn'] for r in rl]):+.2f} | {_mean([r['dla_mlp'] for r in rl]):+.2f} "
            f"| {_mean([r['delta'] for r in sa]):+.2f} | {_mean([r['delta'] for r in sm]):+.2f} | {fa}/{fm} |"
        )

    lines.append("\n## 3. 1.6 → 1.8 头身份保留 + 空间前瞻右移 + 因果源头阻断\n")
    lines.append(f"- **PaddleOCR-VL-1.6 vs. 1.8 全 192 头因果排序相关性**：Spearman **$\\rho = {rho_16_18:+.3f}$** ($p = {p_16_18:.2e}$)，Top-15 先验覆写头重合 **`{len(top15_p16 & top15_p18)}/15`**！")
    lines.append(f"- **1.8 内部 Text vs. Table 头排序相关性**：Spearman **$\\rho = {rho_tt:+.3f}$** ($p = {p_tt:.2e}$)")
    lines.append(f"- **1.8 L13 Top-4 覆写头**：`{['L13.H'+str(h) for h in l13_p18]}`")
    if col_diffs:
        lines.append(
            f"- **空间前瞻右移（n={len(col_diffs)}）**：L12 视觉头 `{_mean(l12_xs):.3f}` → L13 覆写头 `{_mean(l13_xs):.3f}`，平均右移 **`{_mean(col_diffs):+.3f}` 列**，严格偏右 **`{sum(d > 0 for d in col_diffs)}/{len(col_diffs)}`**！"
        )

    lines.append("\n### Top-10 覆写头（1.8 discovery+selection 发现）\n")
    lines.append("| 排名 | 层.头 | 1.8 Disc ΔM | 1.8 Held ΔM | 1.6 对应 ΔM |")
    lines.append("|---:|---|---:|---:|---:|")
    for idx, ((l, h), v) in enumerate(prior18_ranked[:10], 1):
        lines.append(f"| {idx} | `L{l}.H{h}` | {v:+.3f} | {held18.get((l,h),0.0):+.3f} | {all16.get((l,h),0.0):+.3f} |")

    lines.append("\n### 1.8 L13 因果源头阻断\n")
    lines.append("| 阻断源 | 均值 ΔM | 翻回忠实数 |")
    lines.append("|---|---:|---:|")
    for b in ("zero_L13_p4_full", "mask_target_visual", "mask_other_visual", "mask_decoded_all"):
        sub = [r for r in mask_rows if r["bucket"] == b]
        lines.append(f"| `{b}` | {_mean([r['delta'] for r in sub]):+.3f} | {sum(r['flipped'] for r in sub)}/{len(sub)} |")

    lines.append("\n## 4. 留出集整句救回（含 1.6 → 1.8 零样本跨版本头迁移！）\n")
    lines.append("| 方案 | 评测集 | 样本数 | 忠实/正常通过 | 整句全精确 | 详情 |")
    lines.append("|---|---|---:|---:|---:|---|")
    for m in ("v18_disc_top5", "v18_disc_top10", "zero_shot_from_v16_top10"):
        for ev in ("heldout_restored", "heldout_normal"):
            sub = [r for r in rescue_rows if r["method"] == m and r["eval_set"] == ev]
            ok = sum(r["status"] == ("faithful" if ev == "heldout_restored" else "normal_ok") for r in sub)
            ex_cnt = sum(r["exact"] for r in sub)
            det = "; ".join(f"{r['sample_id'].split('_strong')[0]}:{r['observed']}" for r in sub[:5])
            lines.append(f"| `{m}` | {ev} | {len(sub)} | **{ok}/{len(sub)}** | {ex_cnt}/{len(sub)} | {det} |")

    md = "\n".join(lines) + "\n"
    (OUT_DIR / "summary.md").write_text(md, encoding="utf8")
    print("\n" + md)


if __name__ == "__main__":
    main()

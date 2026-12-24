"""Dissect what L13 Prior-Override heads attend to, causally mask each source bucket,
and test L12-Visual -> L13-Prior path interaction."""

import csv
from pathlib import Path

import torch

from ..config import adapter, load, read, save
from ..interventions.document import block_direct
from ..tasks import formula as formula_task
from ..tasks import table as table_task
from ..tasks import text as text_task
from .prior_scan import _mean, _prepare_sample, _scale_heads, _write_csv

TASKS = dict(text=text_task, table=table_task, formula=formula_task)


def _mask_head_keys(a, layer: int, head_ids: list[int], key_indices: list[int], prep, base_cache):
    """Causally zero attention weights from `head_ids` to `key_indices` at `layer` (re-normalizing
    remaining weights cleanly via exact pre-o_proj recomputation from cached weights & values!)."""
    spec = a.head_spec(layer)
    weights = base_cache[f"weights.{layer}"].float()  # [Hq, K]
    values = base_cache[f"value.{layer}:all"].float()  # [K, Hkv * Dh]
    k_len = weights.shape[-1]
    v = values.reshape(k_len, spec.kv_count, spec.dim)

    mask = torch.ones(k_len, dtype=torch.bool)
    valid = [k for k in key_indices if 0 <= k < k_len]
    if valid:
        mask[valid] = False

    deltas = {}
    for h in head_ids:
        if not valid:
            deltas[h] = torch.zeros(spec.dim)
            continue
        w = weights[h]  # [K]
        kv = spec.kv(h)
        orig_out = w @ v[:, kv, :]  # [Dh]
        w_new = w * mask.to(w)
        denom = w_new.sum()
        if denom > 1e-8:
            w_new = w_new / denom
            new_out = w_new @ v[:, kv, :]
        else:
            new_out = torch.zeros_like(orig_out)
        deltas[h] = new_out - orig_out

    def edit(current):
        out = current.clone()
        for h, d in deltas.items():
            out[0, spec.span(h)] += d.to(out)
        return out

    return {f"head.{layer}": edit}


def run(cfg: dict) -> dict:
    root = Path(cfg["output_root"])
    out_dir = root / "prior_scan"
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = read(root / "manifest.json")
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

    # Key heads from prior_scan discovery:
    prior_heads = [(13, 0), (13, 4), (13, 5), (13, 10), (17, 10)]
    visual_heads = [(12, 4), (15, 7), (10, 0), (14, 11), (12, 13), (12, 12)]
    all_inspect = prior_heads + visual_heads
    inspect_layers = sorted({l for l, _ in all_inspect})
    l13_p_heads = [0, 4, 5, 10]
    l12_v_heads = [4, 13, 12]

    # Collect clear restored (M>0) + balanced clear faithful controls
    restored = []
    faithful = []
    f_cap = dict(text=8, table=6, formula=8)
    f_cnt = dict(text=0, table=0, formula=0)
    for s in samples:
        if s["style"] != "clear" or s["condition"] != "perturbed":
            continue
        if s["subtask"] in ("struct_colspan", "struct_empty"):
            continue
        st = beh.get(s["sample_id"], {}).get("status", "")
        if st == "restored":
            restored.append(s)
        elif st == "faithful" and s["prior_level"] == "strong" and f_cnt[s["task"]] < f_cap[s["task"]]:
            f_cnt[s["task"]] += 1
            faithful.append(s)

    sites = []
    for l in inspect_layers:
        sites.extend([f"weights.{l}", f"head.{l}"])
    sites.extend(["value.13:all", "attn.12", "attn.13"])

    attn_rows = []
    mask_rows = []
    inter_rows = []

    for s in restored + faithful:
        ready = _prepare_sample(a, root, s, samples, normal_raws)
        if ready is None:
            continue
        prep, div = ready
        pid, vid = div["prior_id"], div["visible_id"]
        res = a.forward(prep, capture=sites)
        z = res.logits
        base_m = float(z[pid] - z[vid])
        group = "restored" if beh[s["sample_id"]]["status"] == "restored" else "faithful"
        if group == "restored" and base_m <= 0:
            continue

        # Define mutually exclusive key-index buckets for this sample
        seq_len = prep.query + 1
        prompt_end = prep.meta["prompt"]
        img_set = set(prep.mapping.image_ids)
        tgt_set = set(prep.mapping.target)
        other_vis = sorted(img_set - tgt_set)
        tgt_vis = sorted(tgt_set)
        dec_prefix = list(range(prompt_end, seq_len))
        # Distinguish immediate previous 1-2 decoded tokens vs earlier prefix
        prev_last1 = [seq_len - 1] if seq_len > prompt_end else []
        prev_earlier = list(range(prompt_end, seq_len - 1)) if seq_len > prompt_end + 1 else []
        prompt_non_vis = [i for i in range(prompt_end) if i not in img_set]
        sink0 = [0]
        prompt_other = [i for i in prompt_non_vis if i != 0]

        ids_list = prep.tensors["input_ids"][0].tolist()

        # 1. Record attention mass breakdown for all inspected heads
        for l, h in all_inspect:
            role = "prior" if (l, h) in prior_heads else "visual"
            w = res.cache[f"weights.{l}"][h].float()
            # Top-3 attended keys
            topv, topi = w.topk(min(3, len(w)))
            top_desc = []
            for tv, ti in zip(topv.tolist(), topi.tolist()):
                if ti in tgt_set:
                    lbl = f"TGT_VIS({ti})"
                elif ti in img_set:
                    lbl = f"OTH_VIS({ti})"
                elif ti == 0:
                    lbl = "SINK0"
                elif ti < prompt_end:
                    lbl = f"PRM({a.processor.decode([ids_list[ti]])!r})"
                else:
                    lbl = f"DEC({a.processor.decode([ids_list[ti]])!r})"
                top_desc.append(f"{lbl}:{tv:.2f}")

            attn_rows.append(
                dict(
                    sample_id=s["sample_id"],
                    task=s["task"],
                    subtask=s["subtask"],
                    group=group,
                    role=role,
                    head_id=f"L{l}.H{h}",
                    target_visual=round(float(w[tgt_vis].sum()) if tgt_vis else 0.0, 4),
                    other_visual=round(float(w[other_vis].sum()) if other_vis else 0.0, 4),
                    decoded_last1=round(float(w[prev_last1].sum()) if prev_last1 else 0.0, 4),
                    decoded_earlier=round(float(w[prev_earlier].sum()) if prev_earlier else 0.0, 4),
                    sink0=round(float(w[sink0].sum()), 4),
                    prompt_other=round(float(w[prompt_other].sum()) if prompt_other else 0.0, 4),
                    top3=" | ".join(top_desc),
                )
            )

        # 2. Causal source-bucket masking INSIDE L13 prior heads [0, 4, 5, 10] on restored samples!
        if group == "restored":
            buckets = [
                ("zero_L13_p4_full", {f"head.13": _scale_heads(a.head_spec(13), l13_p_heads, 0.0)}),
                ("mask_target_visual", _mask_head_keys(a, 13, l13_p_heads, tgt_vis, prep, res.cache)),
                ("mask_other_visual", _mask_head_keys(a, 13, l13_p_heads, other_vis, prep, res.cache)),
                ("mask_all_visual", _mask_head_keys(a, 13, l13_p_heads, sorted(img_set), prep, res.cache)),
                ("mask_decoded_last1", _mask_head_keys(a, 13, l13_p_heads, prev_last1, prep, res.cache)),
                ("mask_decoded_all", _mask_head_keys(a, 13, l13_p_heads, dec_prefix, prep, res.cache)),
                ("mask_prompt_and_sink", _mask_head_keys(a, 13, l13_p_heads, prompt_non_vis, prep, res.cache)),
            ]
            # Verify exact reconstruction: masking empty key set must give delta == 0
            empty_check = a.forward(prep, edits=_mask_head_keys(a, 13, l13_p_heads, [], prep, res.cache)).logits
            assert abs(float(empty_check[pid] - empty_check[vid]) - base_m) < 0.05

            for bname, edits in buckets:
                out_z = a.forward(prep, edits=edits).logits
                nm = float(out_z[pid] - out_z[vid])
                mask_rows.append(
                    dict(
                        sample_id=s["sample_id"],
                        task=s["task"],
                        subtask=s["subtask"],
                        split=s["split"],
                        bucket=bname,
                        base_margin=round(base_m, 4),
                        new_margin=round(nm, 4),
                        delta=round(nm - base_m, 4),
                        flipped=(base_m > 0 and nm < 0),
                    )
                )

            # 3. 2x2 Path Interaction: L12 Visual Heads [4,13,12] x L13 Prior Heads [0,4,5,10]
            e_l12 = {f"head.12": _scale_heads(a.head_spec(12), l12_v_heads, 0.0)}
            e_l13 = {f"head.13": _scale_heads(a.head_spec(13), l13_p_heads, 0.0)}
            e_both = {**e_l12, **e_l13}

            # Also check receiver-mediation: zero L12 visual -> capture new attn.13 -> patch only attn.13!
            res_l12 = a.forward(prep, capture=["attn.13"], edits=e_l12)
            m_l12 = float(res_l12.logits[pid] - res_l12.logits[vid])
            m_l13 = float(a.forward(prep, edits=e_l13).logits[pid] - a.forward(prep, edits=e_l13).logits[vid])
            # Wait: call once and unpack cleanly
            z13 = a.forward(prep, edits=e_l13).logits
            m_l13 = float(z13[pid] - z13[vid])
            z_both = a.forward(prep, edits=e_both).logits
            m_both = float(z_both[pid] - z_both[vid])

            # Receiver mediation L12 -> L13: inject L12-ablated attn.13 into clean forward
            z_med = a.forward(prep, edits={"attn.13": res_l12.cache["attn.13"]}).logits
            m_med = float(z_med[pid] - z_med[vid])
            # Clamp L13 at baseline while ablating L12
            z_clamp = a.forward(prep, edits={**e_l12, "attn.13": res.cache["attn.13"]}).logits
            m_clamp = float(z_clamp[pid] - z_clamp[vid])

            te_12 = m_l12 - base_m
            te_13 = m_l13 - base_m
            te_both = m_both - base_m
            inter_rows.append(
                dict(
                    sample_id=s["sample_id"],
                    task=s["task"],
                    subtask=s["subtask"],
                    base_margin=round(base_m, 4),
                    d_L12_vis=round(te_12, 4),
                    d_L13_pri=round(te_13, 4),
                    d_both=round(te_both, 4),
                    interaction=round(te_both - (te_12 + te_13), 4),
                    L12_to_L13_mediation=round(m_med - base_m, 4),
                    L12_L13_blocking=round(m_l12 - m_clamp, 4),
                )
            )

    _write_csv(out_dir / "l13_attention.csv", attn_rows)
    _write_csv(out_dir / "l13_source_mask.csv", mask_rows)
    _write_csv(out_dir / "l12_l13_interaction.csv", inter_rows)

    # Build clean markdown summary
    lines = ["# Layer 13 先验覆写头机制解剖报告\n"]
    lines.append("## 1. 注意力分布对比（改写组 27 条样本均值：到底在看图还是看前文？）\n")
    lines.append("| 角色 | 头 | 目标视觉格 | 其他图像区 | 解码前1字 | 更早解码前缀 | Sink0 | 提示词 | 典型 Top-3 注意力去向 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---|")
    for l, h in all_inspect:
        hid = f"L{l}.H{h}"
        sub = [r for r in attn_rows if r["head_id"] == hid and r["group"] == "restored"]
        role = sub[0]["role"] if sub else ""
        ex = sub[0]["top3"] if sub else ""
        lines.append(
            f"| {role} | `{hid}` | {_mean([r['target_visual'] for r in sub]):.3f} | {_mean([r['other_visual'] for r in sub]):.3f} "
            f"| {_mean([r['decoded_last1'] for r in sub]):.3f} | {_mean([r['decoded_earlier'] for r in sub]):.3f} "
            f"| {_mean([r['sink0'] for r in sub]):.3f} | {_mean([r['prompt_other'] for r in sub]):.3f} | {ex} |"
        )

    lines.append("\n## 2. 因果源头阻断实验（仅屏蔽 `L13.H0/H4/H5/H10` 对不同信息源的注意力）\n")
    lines.append("注：若屏蔽某信息源使 ΔM 显著变负（逼近 `zero_L13_p4_full`），说明这组先验头的覆写信号**因果来自该信息源**。\n")
    lines.append("| 阻断的信息源 | 全部均值 ΔM | Text 均值 ΔM | Table 均值 ΔM | 翻回忠实数 |")
    lines.append("|---|---:|---:|---:|---:|")
    order = [
        "zero_L13_p4_full",
        "mask_target_visual",
        "mask_other_visual",
        "mask_all_visual",
        "mask_decoded_last1",
        "mask_decoded_all",
        "mask_prompt_and_sink",
    ]
    for b in order:
        sub = [r for r in mask_rows if r["bucket"] == b]
        st = [r for r in sub if r["task"] == "text"]
        sb = [r for r in sub if r["task"] == "table"]
        flips = sum(1 for r in sub if r["flipped"])
        lines.append(
            f"| `{b}` | {_mean([r['delta'] for r in sub]):+.3f} | {_mean([r['delta'] for r in st]):+.3f} "
            f"| {_mean([r['delta'] for r in sb]):+.3f} | {flips}/{len(sub)} |"
        )

    lines.append("\n## 3. L12 视觉读出头 (`H4/H13/H12`) → L13 先验覆写头 (`H0/H4/H5/H10`) 通路交互\n")
    lines.append(f"- 单独消融 L12 视觉头均值 ΔM = **{_mean([r['d_L12_vis'] for r in inter_rows]):+.3f}**（推向先验）")
    lines.append(f"- 单独消融 L13 先验头均值 ΔM = **{_mean([r['d_L13_pri'] for r in inter_rows]):+.3f}**（拉回忠实）")
    lines.append(f"- 联合消融均值 ΔM = **{_mean([r['d_both'] for r in inter_rows]):+.3f}**，非加性交互 `both - (L12 + L13)` = **{_mean([r['interaction'] for r in inter_rows]):+.3f}**")
    lines.append(f"- L12 → `attn.13` 中介效应 ME = **{_mean([r['L12_to_L13_mediation'] for r in inter_rows]):+.3f}**，阻断效应 BE = **{_mean([r['L12_L13_blocking'] for r in inter_rows]):+.3f}**\n")

    md = "\n".join(lines) + "\n"
    (out_dir / "l13_dissect.md").write_text(md, encoding="utf8")
    print(md)
    return dict(attn_rows=len(attn_rows), mask_rows=len(mask_rows), inter_rows=len(inter_rows))

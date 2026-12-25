#!/usr/bin/env python3
"""Measure exact (p_s, p_h, p_v, p_ring, p_mean) distributions on:
1. Paddle-1.6: rowspan override (<ucel> vs <ecel>), colspan split (<ecel> vs <lcel>), and ALREADY-CORRECT structural tokens.
2. OvisOCR3: HTML colspan override (<td> vs <td colspan=...>) and colspan count error ("4" vs "5") on real & CF dev tables.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

from PIL import Image
import torch
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText, AutoProcessor

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_ROOT = REPO_ROOT / "data" / "benchmarks"
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from diagnose_table_struct import html_to_otsl_gt, load_jsonl, make_batch
from ocr_mech.interventions.spatial_contrast import build_reference_grid


@torch.inference_mode()
def probe_prefix(model, tok, batch, prefix_str: str, gt_str: str, pr_str: str, merge_sz: int, device: str):
    gt_ids = tok.encode(prefix_str + gt_str, add_special_tokens=False)
    pr_ids = tok.encode(prefix_str + pr_str, add_special_tokens=False)
    div = 0
    while div < len(gt_ids) and div < len(pr_ids) and gt_ids[div] == pr_ids[div]:
        div += 1
    prefix_ids = gt_ids[:div]
    gt_tok = gt_ids[div]
    pr_tok = pr_ids[div]

    img_tok_id = model.config.image_token_id
    grid = batch["image_grid_thw"][0].tolist()
    gh, gw = int(grid[1] // merge_sz), int(grid[2] // merge_sz)
    vis_idx = (batch["input_ids"][0] == img_tok_id).nonzero().flatten()

    cap = {}
    def hook(mod, args, kwargs):
        cap["emb"] = kwargs["inputs_embeds"]
        cap["pos"] = kwargs["position_ids"]
        raise StopIteration()
    lm = model.model.language_model
    h = lm.register_forward_pre_hook(hook, with_kwargs=True)
    try:
        model(**batch, use_cache=False)
    except StopIteration:
        pass
    finally:
        h.remove()

    emb_s = cap["emb"]
    pos_1 = cap["pos"]
    attn_1 = batch["attention_mask"].to(device)
    v_s = emb_s[0, vis_idx, :]

    ops = [
        ("s", v_s),
        ("h", build_reference_grid(v_s, gh, gw, "horizontal", dilation=1)),
        ("v", build_reference_grid(v_s, gh, gw, "vertical", dilation=1)),
        ("r", build_reference_grid(v_s, gh, gw, "2d_ring")),
        ("m", build_reference_grid(v_s, gh, gw, "mean_erased")),
    ]

    pref_t = torch.tensor([prefix_ids], device=device, dtype=batch["input_ids"].dtype)
    pref_emb = lm.embed_tokens(pref_t)
    plen = len(prefix_ids)
    last_pos = pos_1[:, :, -1:] if pos_1.ndim == 3 else pos_1[:, -1:]
    offs = torch.arange(1, plen + 1, device=device, dtype=pos_1.dtype)
    pref_pos = last_pos + (offs.view(1, 1, -1) if pos_1.ndim == 3 else offs.view(1, -1))
    full_pos = torch.cat([pos_1, pref_pos], dim=-1)
    full_attn = F.pad(attn_1, (0, plen), value=1)
    lm_head = model.get_output_embeddings()

    out_d = {"gt_tok": tok.decode([gt_tok]), "pr_tok": tok.decode([pr_tok])}
    for name, vg in ops:
        e = emb_s.clone()
        e[0, vis_idx, :] = vg
        e = torch.cat([e, pref_emb], dim=1)
        out = lm(inputs_embeds=e, position_ids=full_pos, attention_mask=full_attn, use_cache=False)
        lg = lm_head(out.last_hidden_state[:, -1:, :])[0, 0].float()
        p = F.softmax(lg, dim=-1)
        out_d[name] = (float(p[gt_tok]), float(p[pr_tok]), tok.decode([int(lg.argmax())]))
    return out_d


def fmt(res):
    s_gt, s_pr, t1 = res["s"]
    h_gt, h_pr, _ = res["h"]
    v_gt, v_pr, _ = res["v"]
    r_gt, r_pr, _ = res["r"]
    eps = 1e-2
    gh_gt = math.log((s_gt + eps) / (h_gt + eps))
    gv_gt = math.log((s_gt + eps) / (v_gt + eps))
    gh_pr = math.log((s_pr + eps) / (h_pr + eps))
    gv_pr = math.log((s_pr + eps) / (v_pr + eps))
    return (
        f"gt={res['gt_tok']!r} pr={res['pr_tok']!r} (top1={t1!r}) | "
        f"p_s=({s_gt:.3f},{s_pr:.3f}) p_h=({h_gt:.3f},{h_pr:.3f}) p_v=({v_gt:.3f},{v_pr:.3f}) p_r=({r_gt:.3f},{r_pr:.3f}) | "
        f"maxG(e=0.01): gt={max(gh_gt,gv_gt):+.2f} vs pr={max(gh_pr,gv_pr):+.2f}"
    )


def main():
    device = "cuda:0"
    cf_dev = {r["sample_id"]: r for r in load_jsonl(BENCH_ROOT / "table_struct" / "cf_table_dev.jsonl")}
    real_dev = {r["sample_id"]: r for r in load_jsonl(BENCH_ROOT / "table_struct" / "real_table_dev.jsonl")}

    # --- 1. Paddle-1.6 ---
    print("=== PADDLE-1.6 ROWSPAN OVERRIDE + CORRECT CONTROLS ===", flush=True)
    proc = AutoProcessor.from_pretrained("runs/local-model", local_files_only=True)
    tok = proc.tokenizer
    model = AutoModelForImageTextToText.from_pretrained("runs/local-model", local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
    merge_sz = proc.image_processor.merge_size
    size_cfg = dict(proc.image_processor.size, longest_edge=1003520)

    # Rowspan override failures: row 4 col 0 is gt=<ecel>, pr=<ucel>
    for sid in ["cf_rs_bio_cell_xmerge_csplit_clear", "cf_rs_econ_policy_xmerge_csplit_clear", "cf_rs_geo_climate_xmerge_csplit_weak", "cf_rs_chem_acid_xmerge_csplit_weak"]:
        r = cf_dev[sid]
        otsl = html_to_otsl_gt(r["gt"])
        # Split before last row (<nl> before row 4)
        rows = otsl.split("<nl>")
        pref = "<nl>".join(rows[:4]) + "<nl>"
        img = Image.open((BENCH_ROOT / r["image"]).resolve()).convert("RGB")
        b = make_batch(proc, "paddle", img, size_cfg, "", device)
        print("FAIL RS:", sid, "->", fmt(probe_prefix(model, tok, b, pref, "<ecel>", "<ucel>", merge_sz, device)), flush=True)

    # Correct controls: genuine rowspan (<ucel>) and genuine split (<ecel>) and genuine colspan (<lcel>)
    for sid, gt_t, alt_t, row_idx in [
        ("cf_rs_bio_cell_xmerge_cmerge_clear", "<ucel>", "<ecel>", 4),
        ("cf_rs_bio_cell_xsplit_csplit_clear", "<ecel>", "<ucel>", 4),
        ("cf_cs_region_sales_xmerge_csplit_clear", "<lcel>", "<ecel>", 4),
        ("cf_cs_region_sales_xsplit_csplit_clear", "<ecel>", "<lcel>", 4),
    ]:
        r = cf_dev[sid]
        otsl = html_to_otsl_gt(r["gt"])
        rows = otsl.split("<nl>")
        if row_idx == 4 and "cf_rs_" in sid:
            pref = "<nl>".join(rows[:4]) + "<nl>"
        else:
            # before target <lcel>/<ecel> after 暂停统计
            pref = "<nl>".join(rows[:4]) + "<nl><fcel>华南<fcel>暂停统计"
        img = Image.open((BENCH_ROOT / r["image"]).resolve()).convert("RGB")
        b = make_batch(proc, "paddle", img, size_cfg, "", device)
        print("OK CTRL:", sid, "->", fmt(probe_prefix(model, tok, b, pref, gt_t, alt_t, merge_sz, device)), flush=True)

    del model
    torch.cuda.empty_cache()

    # --- 2. OvisOCR3 ---
    print("\n=== OVISOCR3 HTML COLSPAN & COUNT OVERRIDE + CORRECT CONTROLS ===", flush=True)
    mpath = "/mnt/g/models/OvisOCR3"
    proc = AutoProcessor.from_pretrained(mpath, local_files_only=True)
    tok = proc.tokenizer
    model = AutoModelForImageTextToText.from_pretrained(mpath, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
    vcfg = model.config.vision_config
    merge_sz = getattr(vcfg, "spatial_merge_size", None) or getattr(vcfg, "merge_size", 2)
    ovis_prompt = (Path(mpath) / "prompts" / "document_markdown.txt").read_text(encoding="utf8").strip()

    ov_cf = {r["sample_id"]: r["pred"] for r in load_jsonl(REPO_ROOT / "runs/table_struct_diag/ovis3/cf_dev_base.jsonl")}
    for sid in [
        "cf_cs_region_sales_xmerge_csplit_clear",
        "cf_cs_dept_budget_xmerge_csplit_clear",
        "cf_cs_region_sales_xmerge_cmerge_clear",
        "cf_cs_region_sales_xsplit_csplit_clear",
    ]:
        r = cf_dev[sid]
        pr = ov_cf[sid]
        # Prefix right before target cell (华南</td>) or first context cell (华东</td>)
        anchor = "<td>华南</td>" if "csplit" in sid else "<td>华东</td>"
        idx = pr.find(anchor)
        if idx < 0:
            continue
        pref = pr[: idx + len(anchor)]
        img = Image.open((BENCH_ROOT / r["image"]).resolve()).convert("RGB")
        b = make_batch(proc, "ovis", img, None, ovis_prompt, device)
        want_merge = (r["meta"]["local_x"] == "merge") if "csplit" in sid else (r["meta"]["template_c"] == "merge")
        gt_s = '<td colspan="2">' if want_merge else "<td>"
        pr_s = "<td>" if want_merge else '<td colspan="2">'
        tag = "OK CTRL" if sid.endswith("xsplit_csplit_clear") else "FAIL CS"
        print(tag, sid, "->", fmt(probe_prefix(model, tok, b, pref, gt_s, pr_s, merge_sz, device)), flush=True)

    # Real OmniDocBench Ovis3 failures:
    # 1. bc9d54422e18: 成长性 (<td colspan="5"> vs <td>)
    r1 = real_dev["real_tbl_dev_bc9d54422e18"]
    b1 = make_batch(proc, "ovis", Image.open((BENCH_ROOT / r1["image"]).resolve()).convert("RGB"), None, ovis_prompt, device)
    pref1 = "<table border=1><tr><td>主要财务指标</td><td>2021A</td><td>2022E</td><td>2023E</td><td>2024E</td></tr><tr>"
    print("REAL OVIS bc9d:", fmt(probe_prefix(model, tok, b1, pref1, '<td colspan="5">', "<td>", merge_sz, device)), flush=True)

    # 2. 688d980e0ead: Group 2 colspan="5" vs "4"
    r2 = real_dev["real_tbl_dev_688d980e0ead"]
    b2 = make_batch(proc, "ovis", Image.open((BENCH_ROOT / r2["image"]).resolve()).convert("RGB"), None, ovis_prompt, device)
    pref2 = '<table border="1"><tr><td rowspan="2">Variables</td><td colspan="4">Group 1</td><td colspan="'
    print("REAL OVIS 688d:", fmt(probe_prefix(model, tok, b2, pref2, "5", "4", merge_sz, device)), flush=True)


if __name__ == "__main__":
    main()

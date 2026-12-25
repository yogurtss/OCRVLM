#!/usr/bin/env python3
"""Diagnose baseline table structure failures & spatial contrast signals on DEV sets.

Runs ONLY on dev manifests (``cf_table_dev.jsonl``, ``real_table_dev.jsonl``) — NEVER touches lock splits.
1. Evaluates baseline greedy decoding for PaddleOCR-VL-1.6 (OTSL) and OvisOCR3 (HTML).
2. Computes TEDS, TEDS-S, and 2x2 bidirectional template effects on controlled counterfactuals.
3. At real structural divergence points, probes the exact token probabilities under candidate
   spatial reference operators (S_h, S_v, S_v2, S_2d_ring, S_mean) to discover the true
   physical signal before designing any algorithm.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import sys
import time

from PIL import Image
import torch
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText, AutoProcessor

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_ROOT = REPO_ROOT / "data" / "benchmarks"
OUT_ROOT = REPO_ROOT / "runs" / "table_struct_diag"

sys.path.insert(0, str(REPO_ROOT / "src"))

from ocr_mech.interventions.spatial_contrast import (
    build_reference_grid,
    generate_hncd,
    resolve_eos_ids,
)
from ocr_mech.metrics.table_teds import compute_teds, parse_table_tree


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open(encoding="utf8") if l.strip()]


def parse_grid_map(html_or_otsl: str) -> tuple[int, int, dict[tuple[int, int], tuple[int, int, str]]]:
    """Return (nrows, ncols, {(r, c): (colspan, rowspan, text)}) for top-left anchors."""
    tree = parse_table_tree(html_or_otsl)
    nrows = len(tree.children)
    if nrows == 0:
        return 0, 0, {}
    occupied: set[tuple[int, int]] = set()
    anchors: dict[tuple[int, int], tuple[int, int, str]] = {}
    max_col = 0
    for r, tr in enumerate(tree.children):
        c = 0
        for td in tr.children:
            while (r, c) in occupied:
                c += 1
            cs, rs = td.colspan, td.rowspan
            anchors[(r, c)] = (cs, rs, td.text)
            for dr in range(rs):
                for dc in range(cs):
                    occupied.add((r + dr, c + dc))
            max_col = max(max_col, c + cs)
            c += cs
    return nrows, max_col, anchors


def score_cf_sample(rec: dict, pred: str) -> dict:
    teds, teds_s = compute_teds(rec["gt"], pred)
    nrows, ncols, anchors = parse_grid_map(pred)
    meta = rec["meta"]
    cft = meta["cf_type"]
    ok = False
    obs = ""
    if cft == "colspan":
        tr, tc = meta["target_row"], meta["target_col"]
        cell = anchors.get((tr, tc))
        if cell is not None:
            cs, rs, txt = cell
            obs = f"cs={cs},rs={rs},txt={txt}"
            want_cs = 2 if meta["local_x"] == "merge" else 1
            ok = (cs == want_cs)
        else:
            obs = f"missing_cell(nrows={nrows},ncols={ncols})"
    elif cft == "rowspan":
        tr, tc = meta["target_row"], meta["target_col"]
        cell = anchors.get((tr, tc))
        if cell is not None:
            cs, rs, txt = cell
            obs = f"cs={cs},rs={rs},txt={txt}"
            want_rs = 2 if meta["local_x"] == "merge" else 1
            ok = (rs == want_rs)
        else:
            obs = f"missing_cell(nrows={nrows},ncols={ncols})"
    elif cft == "crossrow_lex":
        a0, b0 = meta["split_parts"]
        # Target: two bottom rows remain separate rows (a0 and b0 in distinct rows) and right col has rowspan=2
        want_rows = meta["n_rows_gt"]
        cell_a = anchors.get((want_rows - 2, 0))
        cell_b = anchors.get((want_rows - 1, 0))
        cell_r = anchors.get((want_rows - 2, 2))
        ok = (
            nrows == want_rows
            and cell_a is not None and a0 in cell_a[2] and b0 not in cell_a[2]
            and cell_b is not None and b0 in cell_b[2]
            and cell_r is not None and cell_r[1] == 2
        )
        obs = f"nrows={nrows}/{want_rows},a={cell_a},b={cell_b},r={cell_r}"
    return {"teds": teds, "teds_s": teds_s, "target_ok": ok, "obs": obs}


def html_to_otsl_gt(html: str) -> str:
    """Convert canonical HTML table GT into PaddleOCR-VL OTSL for teacher-forcing divergence probing."""
    nrows, ncols, anchors = parse_grid_map(html)
    if nrows == 0 or ncols == 0:
        return ""
    grid = [[("<ecel>", "") for _ in range(ncols)] for _ in range(nrows)]
    for (r, c), (cs, rs, txt) in anchors.items():
        if r < nrows and c < ncols:
            grid[r][c] = ("<fcel>", txt) if txt else ("<ecel>", "")
        for dr in range(rs):
            for dc in range(cs):
                if dr == 0 and dc == 0:
                    continue
                rr, cc = r + dr, c + dc
                if rr >= nrows or cc >= ncols:
                    continue
                if dr == 0 and dc > 0:
                    grid[rr][cc] = ("<lcel>", "")
                elif dr > 0 and dc == 0:
                    grid[rr][cc] = ("<ucel>", "")
                else:
                    grid[rr][cc] = ("<xcel>", "")
    lines = []
    for r in range(nrows):
        lines.append("".join(f"{tag}{txt}" for tag, txt in grid[r]))
    return "<nl>".join(lines) + "<nl>"


def make_batch(processor, arch: str, img: Image.Image, size_cfg, ovis_prompt: str, device: str):
    if arch == "ovis":
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": ovis_prompt}]}]
        return processor.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        ).to(device)
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "Table Recognition:"}]}]
    return processor.apply_chat_template(
        msgs,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        processor_kwargs={"images_kwargs": {"size": size_cfg}},
    ).to(device)


@torch.inference_mode()
def probe_divergence_operators(
    model,
    tok,
    batch: dict,
    gt_seq: str,
    pred_seq: str,
    merge_sz: int,
    device: str,
) -> dict | None:
    """Find first token divergence between pred_seq and gt_seq and measure p_s vs p_d under 5 spatial operators."""
    gt_ids = tok.encode(gt_seq, add_special_tokens=False)
    pr_ids = tok.encode(pred_seq, add_special_tokens=False)
    div = 0
    while div < len(gt_ids) and div < len(pr_ids) and gt_ids[div] == pr_ids[div]:
        div += 1
    if div >= len(gt_ids) or div >= len(pr_ids):
        return None
    gt_tok = gt_ids[div]
    pr_tok = pr_ids[div]
    prefix_ids = gt_ids[:div]

    # Capture sharp visual embeddings once
    img_tok_id = model.config.image_token_id
    grid = batch["image_grid_thw"][0].tolist()
    gh, gw = int(grid[1] // merge_sz), int(grid[2] // merge_sz)
    vis_idx = (batch["input_ids"][0] == img_tok_id).nonzero().flatten()

    captured = {}

    def cap_hook(mod, args, kwargs):
        captured["inputs_embeds"] = kwargs["inputs_embeds"]
        captured["position_ids"] = kwargs["position_ids"]
        raise StopIteration()

    lm = model.model.language_model
    h = lm.register_forward_pre_hook(cap_hook, with_kwargs=True)
    try:
        model(**batch, use_cache=False)
    except StopIteration:
        pass
    finally:
        h.remove()

    emb_sharp = captured["inputs_embeds"]
    pos_1 = captured["position_ids"]
    attn_1 = batch["attention_mask"].to(device)
    v_sharp = emb_sharp[0, vis_idx, :]

    ops = [
        ("sharp", v_sharp),
        ("horiz_d1", build_reference_grid(v_sharp, gh, gw, "horizontal", dilation=1)),
        ("vert_d1", build_reference_grid(v_sharp, gh, gw, "vertical", dilation=1)),
        ("vert_d2", build_reference_grid(v_sharp, gh, gw, "vertical", dilation=2)),
        ("ring_2d", build_reference_grid(v_sharp, gh, gw, "2d_ring")),
        ("mean_erased", build_reference_grid(v_sharp, gh, gw, "mean_erased")),
    ]

    embed_tok = lm.embed_tokens
    lm_head = model.get_output_embeddings()
    if prefix_ids:
        pref_t = torch.tensor([prefix_ids], device=device, dtype=batch["input_ids"].dtype)
        pref_emb = embed_tok(pref_t)
        pref_len = len(prefix_ids)
        last_pos = pos_1[:, :, -1:] if pos_1.ndim == 3 else pos_1[:, -1:]
        offs = torch.arange(1, pref_len + 1, device=device, dtype=pos_1.dtype)
        if pos_1.ndim == 3:
            pref_pos = last_pos + offs.view(1, 1, -1)
        else:
            pref_pos = last_pos + offs.view(1, -1)
        full_pos = torch.cat([pos_1, pref_pos], dim=-1)
        full_attn = F.pad(attn_1, (0, pref_len), value=1)
    else:
        pref_emb = None
        full_pos = pos_1
        full_attn = attn_1

    probs = {}
    for name, v_grid in ops:
        e = emb_sharp.clone()
        e[0, vis_idx, :] = v_grid
        if pref_emb is not None:
            e = torch.cat([e, pref_emb], dim=1)
        out = lm(inputs_embeds=e, position_ids=full_pos, attention_mask=full_attn, use_cache=False)
        lg = lm_head(out.last_hidden_state[:, -1:, :])[0, 0].float()
        p = F.softmax(lg, dim=-1)
        probs[name] = {
            "p_gt": float(p[gt_tok].item()),
            "p_pr": float(p[pr_tok].item()),
            "top1_tok": tok.decode([int(lg.argmax().item())], skip_special_tokens=False),
            "top1_p": float(p.max().item()),
        }

    return {
        "div_step": div,
        "gt_tok": tok.decode([gt_tok], skip_special_tokens=False),
        "pr_tok": tok.decode([pr_tok], skip_special_tokens=False),
        "gh": gh,
        "gw": gw,
        "probs": probs,
    }


def run_model(model_name: str, arch: str, model_path: str, manifests: dict[str, Path], device: str = "cuda:0"):
    print(f"\n================ {model_name} ({arch}) ================", flush=True)
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    tok = processor.tokenizer
    model = AutoModelForImageTextToText.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=False, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device).eval()

    eos_ids = resolve_eos_ids(model, tok)
    merge_sz = getattr(processor.image_processor, "merge_size", None)
    if merge_sz is None:
        vcfg = model.config.vision_config
        merge_sz = getattr(vcfg, "spatial_merge_size", None) or getattr(vcfg, "merge_size", 2)
    size_cfg = dict(processor.image_processor.size, longest_edge=1003520) if arch == "paddle" else None
    ovis_prompt = "Convert the table into HTML format faithfully."
    if arch == "ovis":
        pfile = Path(model_path) / "prompts" / "document_markdown.txt"
        if pfile.exists():
            ovis_prompt = pfile.read_text(encoding="utf8").strip()

    out_dir = OUT_ROOT / model_name
    out_dir.mkdir(parents=True, exist_ok=True)

    for split_name, mpath in manifests.items():
        records = load_jsonl(mpath)
        pred_file = out_dir / f"{split_name}_base.jsonl"
        cached = {r["sample_id"]: r for r in load_jsonl(pred_file)} if pred_file.exists() else {}

        t0 = time.perf_counter()
        with pred_file.open("a" if cached else "w", encoding="utf8") as fout:
            for idx, rec in enumerate(records, 1):
                sid = rec["sample_id"]
                if sid in cached:
                    continue
                img = Image.open((BENCH_ROOT / rec["image"]).resolve()).convert("RGB")
                batch = make_batch(processor, arch, img, size_cfg, ovis_prompt, device)
                gids, _ = generate_hncd(
                    model, batch, eos_ids, None, alpha=0.0, reference_mode="none", max_new_tokens=1024, merge_size=merge_sz, tokenizer=tok
                )
                pred = processor.decode(gids, skip_special_tokens=True)
                row = {"sample_id": sid, "pred": pred, "n_tokens": len(gids)}
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                fout.flush()
                cached[sid] = row
                if idx % 20 == 0 or idx == len(records):
                    print(f"  [{split_name}] {idx}/{len(records)} ({time.perf_counter()-t0:.1f}s)", flush=True)

        # Evaluate & probe failures
        probes = []
        if split_name == "cf_dev":
            by_bucket = collections.defaultdict(list)
            for rec in records:
                sc = score_cf_sample(rec, cached[rec["sample_id"]]["pred"])
                m = rec["meta"]
                key = (m["cf_type"], m.get("line_style"), m.get("local_x"), m.get("template_c"))
                by_bucket[key].append((rec, sc))
            print(f"\n  --- {model_name} CF_DEV Breakdown ---", flush=True)
            for key in sorted(by_bucket.keys()):
                items = by_bucket[key]
                acc = sum(s["target_ok"] for _, s in items) / len(items)
                ts = sum(s["teds_s"] for _, s in items) / len(items)
                print(f"    {key}: target_ok={sum(s['target_ok'] for _, s in items)}/{len(items)} ({acc*100:.1f}%), TEDS-S={ts*100:.2f}", flush=True)

            # Probe up to 24 failures on cf_dev
            fails = [(r, cached[r["sample_id"]]["pred"]) for r in records if not score_cf_sample(r, cached[r["sample_id"]]["pred"])["target_ok"]]
            print(f"  Total CF_DEV target failures: {len(fails)}/{len(records)}. Probing up to 24...", flush=True)
            for rec, pred in fails[:24]:
                img = Image.open((BENCH_ROOT / rec["image"]).resolve()).convert("RGB")
                batch = make_batch(processor, arch, img, size_cfg, ovis_prompt, device)
                gt_seq = html_to_otsl_gt(rec["gt"]) if arch == "paddle" else rec["gt"]
                pr = probe_divergence_operators(model, tok, batch, gt_seq, pred, merge_sz, device)
                if pr:
                    pr["sample_id"] = rec["sample_id"]
                    pr["cf_type"] = rec["meta"]["cf_type"]
                    pr["local_x"] = rec["meta"].get("local_x")
                    pr["template_c"] = rec["meta"].get("template_c")
                    probes.append(pr)
        else:
            teds_all, tedss_all, tedss_span, tedss_plain = [], [], [], []
            fails = []
            for rec in records:
                pred = cached[rec["sample_id"]]["pred"]
                t, ts = compute_teds(rec["gt"], pred)
                teds_all.append(t)
                tedss_all.append(ts)
                if rec["meta"]["has_span"]:
                    tedss_span.append(ts)
                else:
                    tedss_plain.append(ts)
                if ts < 0.999:
                    fails.append((ts, rec, pred))
            print(
                f"\n  --- {model_name} REAL_DEV ({len(records)} tables) ---\n"
                f"    TEDS={sum(teds_all)/len(teds_all)*100:.2f} | TEDS-S={sum(tedss_all)/len(tedss_all)*100:.2f} "
                f"(span={sum(tedss_span)/max(len(tedss_span),1)*100:.2f}, plain={sum(tedss_plain)/max(len(tedss_plain),1)*100:.2f}) | "
                f"imperfect_struct={len(fails)}/{len(records)}",
                flush=True,
            )
            fails.sort(key=lambda x: x[0])
            for ts, rec, pred in fails[:20]:
                img = Image.open((BENCH_ROOT / rec["image"]).resolve()).convert("RGB")
                batch = make_batch(processor, arch, img, size_cfg, ovis_prompt, device)
                gt_seq = html_to_otsl_gt(rec["gt"]) if arch == "paddle" else rec["gt"]
                pr = probe_divergence_operators(model, tok, batch, gt_seq, pred, merge_sz, device)
                if pr:
                    pr["sample_id"] = rec["sample_id"]
                    pr["teds_s"] = round(ts, 4)
                    pr["has_span"] = rec["meta"]["has_span"]
                    probes.append(pr)

        (out_dir / f"{split_name}_probes.json").write_text(json.dumps(probes, indent=2, ensure_ascii=False), encoding="utf8")

    del model
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=str, default="paddle16,ovis3")
    args = parser.parse_args()
    manifests = {
        "cf_dev": BENCH_ROOT / "table_struct" / "cf_table_dev.jsonl",
        "real_dev": BENCH_ROOT / "table_struct" / "real_table_dev.jsonl",
    }
    wanted = [x.strip() for x in args.models.split(",") if x.strip()]
    registry = {
        "paddle16": ("paddle", "runs/local-model"),
        "paddle18": ("paddle", "/mnt/g/models/paddleocr-vl-18"),
        "ovis3": ("ovis", "/mnt/g/models/OvisOCR3"),
    }
    for m in wanted:
        arch, path = registry[m]
        run_model(m, arch, path, manifests)


if __name__ == "__main__":
    main()

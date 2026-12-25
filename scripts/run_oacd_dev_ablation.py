#!/usr/bin/env python3
"""Controlled DEV-set ablation for Orthogonal Axial Neighbor-Contrastive Decoding (OACD).

Compares lexical-only HNCD v2 vs horizontal/vertical/2d_ring/mean/max structural contrast
strictly on DEV benchmarks:
  - ``cf_table_dev.jsonl`` (92 controlled 2x2 table structural counterfactuals)
  - ``real_table_dev.jsonl`` (50 disjoint real OmniDocBench tables)
  - ``mini_paddle_dev.jsonl`` (391 blocks: joint Q1 OCR + Q2/Q3 CER + 59 tables)

Resumable per sample; NEVER touches lockbox or full_eval splits.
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
from transformers import AutoModelForImageTextToText, AutoProcessor

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_ROOT = REPO_ROOT / "data" / "benchmarks"
OUT_ROOT = REPO_ROOT / "runs" / "oacd_dev_ablation"

sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from diagnose_table_struct import load_jsonl, make_batch, parse_grid_map, score_cf_sample
import eval_mini_suite as em
from ocr_mech.interventions.spatial_contrast import (
    build_multichar_mask,
    build_subword_continuation_tables,
    build_table_struct_vocab,
    generate_hncd,
    resolve_eos_ids,
)
from ocr_mech.metrics.table_teds import compute_teds


METHODS = {
    "baseline": dict(alpha=0.0, reference_mode="none", struct_mode="none", alpha_struct=0.0),
    "hncd_v2_lex": dict(
        alpha=2.2, eps=2e-4, reference_mode="horizontal", top_k=16, min_prob=8e-4, max_gain_clip=5.0,
        non_expanding_bpe=True, preserve_leading_space=True, block_midword_space=True, verify_prefix_split=True,
        struct_mode="none", alpha_struct=0.0,
    ),
    "struct_h": dict(
        alpha=2.2, eps=2e-4, reference_mode="horizontal", top_k=16, min_prob=8e-4, max_gain_clip=5.0,
        non_expanding_bpe=True, preserve_leading_space=True, block_midword_space=True, verify_prefix_split=True,
        struct_mode="horizontal", alpha_struct=2.0, eps_struct=1e-2, min_prob_struct=5e-3,
    ),
    "struct_v": dict(
        alpha=2.2, eps=2e-4, reference_mode="horizontal", top_k=16, min_prob=8e-4, max_gain_clip=5.0,
        non_expanding_bpe=True, preserve_leading_space=True, block_midword_space=True, verify_prefix_split=True,
        struct_mode="vertical", alpha_struct=2.0, eps_struct=1e-2, min_prob_struct=5e-3,
    ),
    "struct_2d_ring": dict(
        alpha=2.2, eps=2e-4, reference_mode="horizontal", top_k=16, min_prob=8e-4, max_gain_clip=5.0,
        non_expanding_bpe=True, preserve_leading_space=True, block_midword_space=True, verify_prefix_split=True,
        struct_mode="2d_ring", alpha_struct=2.0, eps_struct=1e-2, min_prob_struct=5e-3,
    ),
    "oacd_mean": dict(
        alpha=2.2, eps=2e-4, reference_mode="horizontal", top_k=16, min_prob=8e-4, max_gain_clip=5.0,
        non_expanding_bpe=True, preserve_leading_space=True, block_midword_space=True, verify_prefix_split=True,
        struct_mode="mean", alpha_struct=2.0, eps_struct=1e-2, min_prob_struct=5e-3,
    ),
    "oacd_max_e01": dict(
        alpha=2.2, eps=2e-4, reference_mode="horizontal", top_k=16, min_prob=8e-4, max_gain_clip=5.0,
        non_expanding_bpe=True, preserve_leading_space=True, block_midword_space=True, verify_prefix_split=True,
        struct_mode="max", alpha_struct=2.0, eps_struct=1e-2, min_prob_struct=5e-3,
    ),
    "oacd_max_e002": dict(
        alpha=2.2, eps=2e-4, reference_mode="horizontal", top_k=16, min_prob=8e-4, max_gain_clip=5.0,
        non_expanding_bpe=True, preserve_leading_space=True, block_midword_space=True, verify_prefix_split=True,
        struct_mode="max", alpha_struct=2.0, eps_struct=2e-3, min_prob_struct=5e-3,
    ),
}


def summarize_table_split(split_name: str, records: list[dict], preds: dict[str, dict], base_preds: dict[str, dict] | None):
    teds_l, tedss_l = [], []
    span_ts, plain_ts = [], []
    exact_struct = 0
    win_ts, loss_ts = 0, 0
    win_t, loss_t = 0, 0
    lat_sum, base_lat_sum = 0.0, 0.0
    cf_tok_ok = 0

    for r in records:
        sid = r["sample_id"]
        pr = preds[sid]["pred"]
        lat_sum += float(preds[sid].get("latency_s", 0.0))
        t, ts = compute_teds(r["gt"], pr)
        teds_l.append(t)
        tedss_l.append(ts)
        if ts >= 0.9999:
            exact_struct += 1
        if r.get("meta", {}).get("has_span"):
            span_ts.append(ts)
        elif "has_span" in r.get("meta", {}):
            plain_ts.append(ts)
        if split_name == "cf_dev":
            cf_tok_ok += int(score_cf_sample(r, pr)["target_ok"])
        if base_preds and sid in base_preds:
            base_lat_sum += float(base_preds[sid].get("latency_s", 0.0))
            bt, bts = compute_teds(r["gt"], base_preds[sid]["pred"])
            if ts > bts + 1e-5:
                win_ts += 1
            elif ts < bts - 1e-5:
                loss_ts += 1
            if t > bt + 1e-5:
                win_t += 1
            elif t < bt - 1e-5:
                loss_t += 1

    n = len(records)
    return {
        "n": n,
        "teds": round(sum(teds_l) / n * 100, 2),
        "teds_s": round(sum(tedss_l) / n * 100, 2),
        "span_teds_s": round(sum(span_ts) / len(span_ts) * 100, 2) if span_ts else None,
        "plain_teds_s": round(sum(plain_ts) / len(plain_ts) * 100, 2) if plain_ts else None,
        "exact_struct": exact_struct,
        "cf_target_ok": cf_tok_ok if split_name == "cf_dev" else None,
        "ts_win_loss": f"{win_ts}W/{loss_ts}L",
        "t_win_loss": f"{win_t}W/{loss_t}L",
        "lat_ratio": round(lat_sum / base_lat_sum, 3) if base_lat_sum > 0 else 1.0,
    }


def run_ablation(model_name: str, arch: str, model_path: str, splits: list[str], method_names: list[str], device: str = "cuda:0"):
    print(f"\n================ OACD DEV ABLATION: {model_name} ({arch}) ================", flush=True)
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    tok = processor.tokenizer
    model = AutoModelForImageTextToText.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=False, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device).eval()

    vocab_size = model.get_output_embeddings().weight.shape[0]
    max_reg = 100272 if arch == "paddle" else None
    mc_mask = build_multichar_mask(tok, vocab_size, max_regular_id=max_reg)
    cont_tables = build_subword_continuation_tables(tok, vocab_size, max_regular_id=max_reg)
    struct_vocab = build_table_struct_vocab(tok, vocab_size)
    eos_ids = resolve_eos_ids(model, tok)
    merge_sz = getattr(processor.image_processor, "merge_size", None)
    if merge_sz is None:
        vcfg = model.config.vision_config
        merge_sz = getattr(vcfg, "spatial_merge_size", None) or getattr(vcfg, "merge_size", 2)

    size_cfg = dict(processor.image_processor.size, longest_edge=1003520) if arch == "paddle" else None
    ovis_prompts = None
    if arch == "ovis":
        pdir = Path(model_path) / "prompts"
        ovis_prompts = {
            "text": (pdir / "plain_ocr.txt").read_text(encoding="utf8").strip(),
            "table": (pdir / "document_markdown.txt").read_text(encoding="utf8").strip(),
            "formula": (pdir / "formula_recognition.txt").read_text(encoding="utf8").strip(),
        }

    manifest_map = {
        "cf_dev": BENCH_ROOT / "table_struct" / "cf_table_dev.jsonl",
        "real_dev": BENCH_ROOT / "table_struct" / "real_table_dev.jsonl",
        "mini_dev": BENCH_ROOT / "mini_suite" / "mini_paddle_dev.jsonl",
    }

    out_dir = OUT_ROOT / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    max_new_map = {"text": 512, "formula": 512, "table": 1024, "document": 1024}

    for sp in splits:
        records = load_jsonl(manifest_map[sp])
        print(f"\n--- Split: {sp} (n={len(records)}) ---", flush=True)
        base_preds = None
        summary_rows = []
        for mname in method_names:
            cfg = METHODS[mname]
            out_path = out_dir / f"{sp}_{mname}.jsonl"
            cached = {r["sample_id"]: r for r in load_jsonl(out_path)} if out_path.exists() else {}
            t_start = time.perf_counter()
            with out_path.open("a" if cached else "w", encoding="utf8") as fout:
                for idx, rec in enumerate(records, 1):
                    sid = rec["sample_id"]
                    if sid in cached:
                        continue
                    img = Image.open((BENCH_ROOT / rec["image"]).resolve()).convert("RGB")
                    task = rec.get("task", "table")
                    max_new = max_new_map.get(task, 512)
                    if arch == "ovis":
                        prompt = ovis_prompts.get(task, ovis_prompts["text"])
                        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
                        batch = processor.apply_chat_template(
                            msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
                        ).to(device)
                    else:
                        prompt = rec.get("prompt") or ("Table Recognition:" if task == "table" else "OCR:")
                        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
                        batch = processor.apply_chat_template(
                            msgs,
                            tokenize=True,
                            add_generation_prompt=True,
                            return_dict=True,
                            return_tensors="pt",
                            processor_kwargs={"images_kwargs": {"size": size_cfg}},
                        ).to(device)

                    use_sv = struct_vocab if task in ("table", "document") else None
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    gids, n_chg = generate_hncd(
                        model,
                        batch,
                        eos_ids,
                        mc_mask,
                        alpha=cfg.get("alpha", 0.0),
                        eps=cfg.get("eps", 1e-3),
                        max_new_tokens=max_new,
                        merge_size=merge_sz,
                        tokenizer=tok,
                        reference_mode=cfg.get("reference_mode", "none"),
                        top_k=cfg.get("top_k", 0),
                        min_prob=cfg.get("min_prob", 0.0),
                        max_gain_clip=cfg.get("max_gain_clip"),
                        non_expanding_bpe=cfg.get("non_expanding_bpe", False),
                        preserve_leading_space=cfg.get("preserve_leading_space", False),
                        block_midword_space=cfg.get("block_midword_space", False),
                        verify_prefix_split=cfg.get("verify_prefix_split", False),
                        continuation_tables=cont_tables if cfg.get("non_expanding_bpe") else None,
                        struct_vocab=use_sv,
                        struct_mode=cfg.get("struct_mode", "none"),
                        alpha_struct=cfg.get("alpha_struct", 0.0),
                        eps_struct=cfg.get("eps_struct", 1e-2),
                        min_prob_struct=cfg.get("min_prob_struct", 5e-3),
                    )
                    torch.cuda.synchronize()
                    dt = time.perf_counter() - t0
                    row = {
                        "sample_id": sid,
                        "source": rec.get("source", sp),
                        "quadrant": rec.get("quadrant", "Q2_normal_clear"),
                        "task": task,
                        "pred": processor.decode(gids, skip_special_tokens=True),
                        "n_tokens": len(gids),
                        "latency_s": round(dt, 4),
                        "triggers": n_chg,
                    }
                    fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fout.flush()
                    cached[sid] = row
                    if idx % 30 == 0 or idx == len(records):
                        print(f"  [{sp}/{mname}] {idx}/{len(records)} ({time.perf_counter()-t_start:.1f}s)", flush=True)

            if mname == "baseline":
                base_preds = cached

            if sp == "mini_dev":
                base_path = out_dir / f"{sp}_baseline.jsonl"
                sc = em.evaluate(manifest_map[sp], out_path, base_path if mname != "baseline" and base_path.exists() else None)
                q1 = sc["Q1_faithful"]["total"]["faithful_recall"] * 100
                chaos = sc["Q1_faithful"]["by_source"].get("chaos_bench_block", {}).get("faithful_recall", 0.0) * 100
                q2 = sc["Q2_normal_clear"]["total"]["mean_cer"]
                q3 = sc["Q3_degraded_normal"]["total"]["mean_cer"]
                tbl = sc["Q_table_teds"]["total"]
                lat = sc["Q4_efficiency"].get("latency_ratio_vs_base") or 1.0
                row_s = dict(
                    method=mname, Q1=round(q1, 2), CHAOS=round(chaos, 2), Q2_CER=q2, Q3_CER=q3,
                    TEDS=round(tbl["mean_teds"] * 100, 2), TEDS_S=round(tbl["mean_teds_s"] * 100, 2),
                    tbl_WL=f"{tbl.get('win',0)}W/{tbl.get('loss',0)}L", lat=lat,
                )
                print("  RESULT:", row_s, flush=True)
                summary_rows.append(row_s)
            else:
                st = summarize_table_split(sp, records, cached, base_preds if mname != "baseline" else None)
                st["method"] = mname
                print("  RESULT:", st, flush=True)
                summary_rows.append(st)

        (out_dir / f"{sp}_summary.json").write_text(json.dumps(summary_rows, indent=2, ensure_ascii=False), encoding="utf8")

    del model
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="paddle16")
    parser.add_argument("--splits", type=str, default="cf_dev,real_dev")
    parser.add_argument("--methods", type=str, default="baseline,hncd_v2_lex,struct_h,struct_v,struct_2d_ring,oacd_mean,oacd_max_e01,oacd_max_e002")
    args = parser.parse_args()
    registry = {
        "paddle16": ("paddle", "runs/local-model"),
        "paddle18": ("paddle", "/mnt/g/models/paddleocr-vl-18"),
        "ovis3": ("ovis", "/mnt/g/models/OvisOCR3"),
    }
    arch, path = registry[args.model]
    run_ablation(
        args.model,
        arch,
        path,
        [s.strip() for s in args.splits.split(",") if s.strip()],
        [m.strip() for m in args.methods.split(",") if m.strip()],
    )


if __name__ == "__main__":
    main()

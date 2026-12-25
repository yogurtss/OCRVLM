#!/usr/bin/env python3
"""Strictly DEV-only Pareto study for training-free OACD structural calibration on strong models.

Evaluates on PaddleOCR-VL-1.8 (and optionally Paddle-1.6 / OvisOCR3) strictly on DEV table splits:
  - ``cf_dev`` (92 2x2 counterfactual tables)
  - ``real_dev`` (50 real OmniDocBench tables)
  - ``mini_dev_tbl`` (59 tables from mini_paddle_dev.jsonl: 13 OmniDoc + 13 Real5 phone photos + 33 synth)

Tests ONLY clean, textbook Contrastive Decoding controls (no ad-hoc heuristics):
  - Standard relative plausibility constraint: p_s(y) >= beta * max_w p_s(w) (Li et al. 2023; Leng et al. 2024)
  - Orthogonal axis aggregation: max(g_h, g_v) vs mean(g_h, g_v)
  - Bounded contrast scale: (alpha_s, eps_s)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

from PIL import Image
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_ROOT = REPO_ROOT / "data" / "benchmarks"
OUT_ROOT = REPO_ROOT / "runs" / "oacd_dev_pareto"

sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from diagnose_table_struct import load_jsonl
from ocr_mech.interventions.spatial_contrast import (
    build_multichar_mask,
    build_subword_continuation_tables,
    build_table_struct_vocab,
    generate_hncd,
    resolve_eos_ids,
)
from ocr_mech.metrics.table_teds import compute_teds

LEX_V2 = dict(
    alpha=2.2, eps=2e-4, reference_mode="horizontal", top_k=16, min_prob=8e-4, max_gain_clip=5.0,
    non_expanding_bpe=True, preserve_leading_space=True, block_midword_space=True, verify_prefix_split=True,
)

CONFIGS = {
    "baseline": dict(alpha=0.0, reference_mode="none", struct_mode="none", alpha_struct=0.0),
    "hncd_v2_lex": dict(**LEX_V2, struct_mode="none", alpha_struct=0.0),
    "oacd_max_old": dict(**LEX_V2, struct_mode="max", alpha_struct=2.0, eps_struct=1e-2, min_prob_struct=5e-3, rel_plausibility_struct=0.0),
    "oacd_max_b10": dict(**LEX_V2, struct_mode="max", alpha_struct=2.0, eps_struct=1e-2, min_prob_struct=5e-3, rel_plausibility_struct=0.10),
    "oacd_max_b10_s15": dict(**LEX_V2, struct_mode="max", alpha_struct=1.5, eps_struct=2e-2, min_prob_struct=5e-3, rel_plausibility_struct=0.10),
    "oacd_mean_b10": dict(**LEX_V2, struct_mode="mean", alpha_struct=2.0, eps_struct=1e-2, min_prob_struct=5e-3, rel_plausibility_struct=0.10),
    "oacd_mean_b10_s15": dict(**LEX_V2, struct_mode="mean", alpha_struct=1.5, eps_struct=2e-2, min_prob_struct=5e-3, rel_plausibility_struct=0.10),
}


def run_pareto(model_name: str, methods: list[str], device: str = "cuda:0"):
    registry = {
        "paddle16": ("paddle", "runs/local-model", 100272),
        "paddle18": ("paddle", "/mnt/g/models/paddleocr-vl-18", 100272),
        "ovis3": ("ovis", "/mnt/g/models/OvisOCR3", None),
    }
    arch, mpath, max_reg = registry[model_name]
    print(f"\n================ DEV PARETO STUDY: {model_name} ({arch}) ================", flush=True)
    proc = AutoProcessor.from_pretrained(mpath, local_files_only=True, trust_remote_code=False)
    tok = proc.tokenizer
    model = AutoModelForImageTextToText.from_pretrained(
        mpath, local_files_only=True, trust_remote_code=False, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device).eval()

    vs = model.get_output_embeddings().weight.shape[0]
    mc_mask = build_multichar_mask(tok, vs, max_regular_id=max_reg)
    cont_tables = build_subword_continuation_tables(tok, vs, max_regular_id=max_reg)
    sv = build_table_struct_vocab(tok, vs)
    eos = resolve_eos_ids(model, tok)
    msz = getattr(proc.image_processor, "merge_size", None)
    if msz is None:
        vcfg = model.config.vision_config
        msz = getattr(vcfg, "spatial_merge_size", None) or getattr(vcfg, "merge_size", 2)
    size_cfg = dict(proc.image_processor.size, longest_edge=1003520) if arch == "paddle" else None
    ovis_prompt = (Path(mpath) / "prompts" / "document_markdown.txt").read_text(encoding="utf8").strip() if arch == "ovis" else ""

    splits = {
        "cf_dev": load_jsonl(BENCH_ROOT / "table_struct" / "cf_table_dev.jsonl"),
        "real_dev": load_jsonl(BENCH_ROOT / "table_struct" / "real_table_dev.jsonl"),
        "mini_dev_tbl": [r for r in load_jsonl(BENCH_ROOT / "mini_suite" / "mini_paddle_dev.jsonl") if r.get("task") == "table"],
    }

    out_dir = OUT_ROOT / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}

    for sp, records in splits.items():
        print(f"\n--- {model_name} / {sp} (n={len(records)}) ---", flush=True)
        base_scores = None
        summary[sp] = []
        for mth in methods:
            cfg = CONFIGS[mth]
            out_path = out_dir / f"{sp}_{mth}.jsonl"
            cached = {r["sample_id"]: r for r in load_jsonl(out_path)} if out_path.exists() else {}
            t_start = time.perf_counter()
            with out_path.open("a" if cached else "w", encoding="utf8") as fout:
                for idx, rec in enumerate(records, 1):
                    sid = rec["sample_id"]
                    if sid in cached:
                        continue
                    img = Image.open((BENCH_ROOT / rec["image"]).resolve()).convert("RGB")
                    if arch == "ovis":
                        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": ovis_prompt}]}]
                        batch = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(device)
                    else:
                        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "Table Recognition:"}]}]
                        batch = proc.apply_chat_template(
                            msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
                            processor_kwargs={"images_kwargs": {"size": size_cfg}},
                        ).to(device)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    gids, n_chg = generate_hncd(
                        model, batch, eos, mc_mask,
                        alpha=cfg.get("alpha", 0.0),
                        eps=cfg.get("eps", 1e-3),
                        max_new_tokens=1024,
                        merge_size=msz,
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
                        struct_vocab=sv if cfg.get("alpha_struct", 0.0) > 0 else None,
                        struct_mode=cfg.get("struct_mode", "none"),
                        alpha_struct=cfg.get("alpha_struct", 0.0),
                        eps_struct=cfg.get("eps_struct", 1e-2),
                        min_prob_struct=cfg.get("min_prob_struct", 5e-3),
                        rel_plausibility_struct=cfg.get("rel_plausibility_struct", 0.0),
                    )
                    torch.cuda.synchronize()
                    dt = time.perf_counter() - t0
                    row = {"sample_id": sid, "pred": proc.decode(gids, skip_special_tokens=True), "n_tokens": len(gids), "latency_s": round(dt, 4), "triggers": n_chg}
                    fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fout.flush()
                    cached[sid] = row

            scores = {r["sample_id"]: compute_teds(r["gt"], cached[r["sample_id"]]["pred"]) for r in records}
            if mth == "baseline":
                base_scores = scores
            teds = sum(v[0] for v in scores.values()) / len(records) * 100
            tedss = sum(v[1] for v in scores.values()) / len(records) * 100
            r5 = [scores[r["sample_id"]] for r in records if r.get("source") == "real5_omnidocbench_block"]
            r5_t = round(sum(v[0] for v in r5) / len(r5) * 100, 2) if r5 else None
            r5_ts = round(sum(v[1] for v in r5) / len(r5) * 100, 2) if r5 else None
            w_ts = sum(1 for sid, (_, ts) in scores.items() if base_scores and ts > base_scores[sid][1] + 1e-5)
            l_ts = sum(1 for sid, (_, ts) in scores.items() if base_scores and ts < base_scores[sid][1] - 1e-5)
            ex = sum(1 for _, ts in scores.values() if ts >= 0.9999)
            rec_s = dict(method=mth, teds=round(teds, 2), teds_s=round(tedss, 2), exact=ex, ts_WL=f"{w_ts}W/{l_ts}L", real5_teds=r5_t, real5_teds_s=r5_ts, sec=round(time.perf_counter() - t_start, 1))
            print(" ", rec_s, flush=True)
            summary[sp].append(rec_s)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf8")
    del model
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="paddle18")
    parser.add_argument("--methods", type=str, default="baseline,hncd_v2_lex,oacd_max_old,oacd_max_b10,oacd_max_b10_s15,oacd_mean_b10,oacd_mean_b10_s15")
    args = parser.parse_args()
    run_pareto(args.model, [x.strip() for x in args.methods.split(",") if x.strip()])


if __name__ == "__main__":
    main()

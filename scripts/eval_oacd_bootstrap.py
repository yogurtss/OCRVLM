#!/usr/bin/env python3
"""Run frozen OACD blind-lockbox table evaluation (cf_table_lock + real_table_lock) and
cluster-bootstrap 95% confidence intervals across all lockbox splits."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_ROOT = REPO_ROOT / "data" / "benchmarks"
OUT_ROOT = REPO_ROOT / "runs" / "oacd_table_lockbox"

sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from diagnose_table_struct import load_jsonl, score_cf_sample
import eval_mini_suite as em
from ocr_mech.interventions.spatial_contrast import (
    build_multichar_mask,
    build_subword_continuation_tables,
    build_table_struct_vocab,
    generate_hncd,
    resolve_eos_ids,
)
from ocr_mech.metrics.table_teds import compute_teds

FROZEN_METHODS = {
    "baseline": dict(alpha=0.0, reference_mode="none", struct_mode="none", alpha_struct=0.0),
    "hncd_v2_lex": dict(
        alpha=2.2, eps=2e-4, reference_mode="horizontal", top_k=16, min_prob=8e-4, max_gain_clip=5.0,
        non_expanding_bpe=True, preserve_leading_space=True, block_midword_space=True, verify_prefix_split=True,
        struct_mode="none", alpha_struct=0.0,
    ),
    "oacd_max": dict(
        alpha=2.2, eps=2e-4, reference_mode="horizontal", top_k=16, min_prob=8e-4, max_gain_clip=5.0,
        non_expanding_bpe=True, preserve_leading_space=True, block_midword_space=True, verify_prefix_split=True,
        struct_mode="max", alpha_struct=2.0, eps_struct=1e-2, min_prob_struct=5e-3,
    ),
}


def cluster_bootstrap_diff(pairs_by_group: dict[str, list[tuple[float, float]]], n_boot: int = 10000, seed: int = 20261225):
    """Paired cluster bootstrap (by group_id) for mean(new - base) in percentage points."""
    g_stats = []
    for vals in pairs_by_group.values():
        diff_sum = sum(y - x for x, y in vals)
        g_stats.append((diff_sum, len(vals)))
    if not g_stats:
        return 0.0, [0.0, 0.0]
    arr = np.asarray(g_stats, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(arr), size=(n_boot, len(arr)))
    sampled = arr[idx].sum(axis=1)
    diffs = 100.0 * sampled[:, 0] / np.maximum(sampled[:, 1], 1.0)
    mean_d = 100.0 * arr[:, 0].sum() / max(arr[:, 1].sum(), 1.0)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return round(float(mean_d), 2), [round(float(lo), 2), round(float(hi), 2)]


def run_table_lockbox(models: list[str], splits: list[str], device: str = "cuda:0"):
    registry = {
        "paddle16": ("paddle", "runs/local-model", 100272),
        "paddle18": ("paddle", "/mnt/g/models/paddleocr-vl-18", 100272),
        "ovis3": ("ovis", "/mnt/g/models/OvisOCR3", None),
    }
    manifest_map = {
        "cf_lock": BENCH_ROOT / "table_struct" / "cf_table_lock.jsonl",
        "real_lock": BENCH_ROOT / "table_struct" / "real_table_lock.jsonl",
    }

    all_results: dict[str, dict] = {}
    for mname in models:
        arch, mpath, max_reg = registry[mname]
        print(f"\n================ FROZEN TABLE LOCKBOX: {mname} ({arch}) ================", flush=True)
        processor = AutoProcessor.from_pretrained(mpath, local_files_only=True, trust_remote_code=False)
        tok = processor.tokenizer
        model = AutoModelForImageTextToText.from_pretrained(
            mpath, local_files_only=True, trust_remote_code=False, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(device).eval()

        vs = model.get_output_embeddings().weight.shape[0]
        mc_mask = build_multichar_mask(tok, vs, max_regular_id=max_reg)
        cont_tables = build_subword_continuation_tables(tok, vs, max_regular_id=max_reg)
        struct_vocab = build_table_struct_vocab(tok, vs)
        eos_ids = resolve_eos_ids(model, tok)
        merge_sz = getattr(processor.image_processor, "merge_size", None)
        if merge_sz is None:
            vcfg = model.config.vision_config
            merge_sz = getattr(vcfg, "spatial_merge_size", None) or getattr(vcfg, "merge_size", 2)
        size_cfg = dict(processor.image_processor.size, longest_edge=1003520) if arch == "paddle" else None
        ovis_prompt = (Path(mpath) / "prompts" / "document_markdown.txt").read_text(encoding="utf8").strip() if arch == "ovis" else ""

        out_dir = OUT_ROOT / mname
        out_dir.mkdir(parents=True, exist_ok=True)
        all_results[mname] = {}

        for sp in splits:
            records = load_jsonl(manifest_map[sp])
            print(f"\n--- {mname} / {sp} (n={len(records)}) ---", flush=True)
            method_preds: dict[str, dict[str, dict]] = {}
            for method_name, cfg in FROZEN_METHODS.items():
                out_path = out_dir / f"{sp}_{method_name}.jsonl"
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
                            batch = processor.apply_chat_template(
                                msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
                            ).to(device)
                        else:
                            msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "Table Recognition:"}]}]
                            batch = processor.apply_chat_template(
                                msgs,
                                tokenize=True,
                                add_generation_prompt=True,
                                return_dict=True,
                                return_tensors="pt",
                                processor_kwargs={"images_kwargs": {"size": size_cfg}},
                            ).to(device)
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        gids, n_chg = generate_hncd(
                            model,
                            batch,
                            eos_ids,
                            mc_mask,
                            alpha=cfg.get("alpha", 0.0),
                            eps=cfg.get("eps", 1e-3),
                            max_new_tokens=1024,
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
                            struct_vocab=struct_vocab if cfg.get("alpha_struct", 0.0) > 0 else None,
                            struct_mode=cfg.get("struct_mode", "none"),
                            alpha_struct=cfg.get("alpha_struct", 0.0),
                            eps_struct=cfg.get("eps_struct", 1e-2),
                            min_prob_struct=cfg.get("min_prob_struct", 5e-3),
                        )
                        torch.cuda.synchronize()
                        dt = time.perf_counter() - t0
                        row = {
                            "sample_id": sid,
                            "pred": processor.decode(gids, skip_special_tokens=True),
                            "n_tokens": len(gids),
                            "latency_s": round(dt, 4),
                            "triggers": n_chg,
                        }
                        fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                        fout.flush()
                        cached[sid] = row
                        if idx % 30 == 0 or idx == len(records):
                            print(f"  [{mname}/{sp}/{method_name}] {idx}/{len(records)} ({time.perf_counter()-t_start:.1f}s)", flush=True)
                method_preds[method_name] = cached

            # Score & paired cluster bootstrap vs baseline
            base_p = method_preds["baseline"]
            base_scores = {r["sample_id"]: compute_teds(r["gt"], base_p[r["sample_id"]]["pred"]) for r in records}
            base_lat = sum(base_p[r["sample_id"]]["latency_s"] for r in records)
            sp_summary = {}
            for method_name, mp in method_preds.items():
                t_list, ts_list, exact_s = [], [], 0
                t_pairs, ts_pairs = collections.defaultdict(list), collections.defaultdict(list)
                w_ts, l_ts, w_t, l_t = 0, 0, 0, 0
                lat_s = 0.0
                for r in records:
                    sid = r["sample_id"]
                    gid = r["group_id"]
                    t, ts = compute_teds(r["gt"], mp[sid]["pred"])
                    bt, bts = base_scores[sid]
                    t_list.append(t)
                    ts_list.append(ts)
                    exact_s += int(ts >= 0.9999)
                    t_pairs[gid].append((bt, t))
                    ts_pairs[gid].append((bts, ts))
                    if ts > bts + 1e-5: w_ts += 1
                    elif ts < bts - 1e-5: l_ts += 1
                    if t > bt + 1e-5: w_t += 1
                    elif t < bt - 1e-5: l_t += 1
                    lat_s += mp[sid]["latency_s"]
                dt_m, dt_ci = cluster_bootstrap_diff(t_pairs)
                dts_m, dts_ci = cluster_bootstrap_diff(ts_pairs)
                res = {
                    "n": len(records),
                    "teds": round(sum(t_list) / len(records) * 100, 2),
                    "teds_s": round(sum(ts_list) / len(records) * 100, 2),
                    "delta_teds": dt_m,
                    "delta_teds_ci95": dt_ci,
                    "delta_teds_s": dts_m,
                    "delta_teds_s_ci95": dts_ci,
                    "exact_struct": exact_s,
                    "ts_WL": f"{w_ts}W/{l_ts}L",
                    "t_WL": f"{w_t}W/{l_t}L",
                    "lat_ratio": round(lat_s / max(base_lat, 1e-6), 3),
                }
                sp_summary[method_name] = res
                print(f"  {method_name:12s}: {res}", flush=True)
            all_results[mname][sp] = sp_summary

        del model
        torch.cuda.empty_cache()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "summary.json").write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=str, default="paddle16,paddle18,ovis3")
    parser.add_argument("--splits", type=str, default="cf_lock,real_lock")
    args = parser.parse_args()
    run_table_lockbox(
        [x.strip() for x in args.models.split(",") if x.strip()],
        [x.strip() for x in args.splits.split(",") if x.strip()],
    )


if __name__ == "__main__":
    main()

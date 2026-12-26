#!/usr/bin/env python3
"""Production unified Dataset -> Task -> Metric evaluator for BVCE across all 1,128 held-out samples.

Evaluates end-to-end `generate_bvce` (and optional ablation control `bvce_lam0`) across all 6
strictly disjoint held-out lockbox suites:
  - cf_lock (92), real_lock (29), mini_lock (375), virgin_lock (240), virgin_lock_v2 (232),
    and context_transfer (160: 128 nested formulas + 32 rowspan tables) = 1,128 unique samples.

Outputs a single crisp Dataset -> Task -> Metric report with 10,000-resample group-clustered
bootstrap 95% confidence intervals and real measured end-to-end wall-clock latency ratios!
"""

from __future__ import annotations

import argparse
import collections
from itertools import chain
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from PIL import Image
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import eval_mini_suite as em  # noqa: E402
from ocr_mech.data.context_pairs import formula_stress, quartets  # noqa: E402
from ocr_mech.interventions.bvce import BVCEConfig, generate_bvce  # noqa: E402
from ocr_mech.interventions.spatial_contrast import (  # noqa: E402
    build_multichar_mask,
    build_subword_continuation_tables,
    build_table_struct_vocab,
    resolve_eos_ids,
)
from ocr_mech.metrics.context import event as ctx_event  # noqa: E402
from ocr_mech.metrics.formula_metrics import formula_canon_cer, formula_canon_exact  # noqa: E402
from ocr_mech.metrics.table_teds import compute_teds  # noqa: E402

BENCH_ROOT = (REPO_ROOT / os.getenv("OCR_BENCH_ROOT", "data/benchmarks")).resolve()
LOCKBOX_SUITES = {
    "cf_lock": BENCH_ROOT / "table_struct/cf_table_lock.jsonl",
    "real_lock": BENCH_ROOT / "table_struct/real_table_lock.jsonl",
    "mini_lock": BENCH_ROOT / "mini_suite/mini_paddle_lock.jsonl",
    "virgin_lock": BENCH_ROOT / "full_suite/virgin_tri_task_lock.jsonl",
    "virgin_lock_v2": BENCH_ROOT / "full_suite/virgin_tri_task_lock_v2.jsonl",
}


def load_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    with p.open(encoding="utf8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def cluster_bootstrap_diff(
    group_deltas: dict[str, tuple[float, float]],
    n_boot: int = 10000,
    seed: int = 20261226,
) -> tuple[float, float, float]:
    if not group_deltas:
        return 0.0, 0.0, 0.0
    arr = np.array(list(group_deltas.values()), dtype=np.float64)
    n_g = len(arr)
    point = float(arr[:, 0].sum() / max(arr[:, 1].sum(), 1e-12))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_g, size=(n_boot, n_g))
    sampled = arr[idx].sum(axis=1)
    vals = sampled[:, 0] / np.maximum(sampled[:, 1], 1e-12)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return point, float(lo), float(hi)


def build_bvce_cfg(method: str) -> BVCEConfig:
    if method == "bvce":
        return BVCEConfig(
            pmi_lambda=0.5,
            verify_mode="global",
            enable_dsha_proposal=True,
            enable_oacd_proposal=True,
        )
    if method == "bvce_c3e":
        return BVCEConfig(
            pmi_lambda=0.5,
            verify_mode="c3e",
            accept_margin=0.5,
            enable_dsha_proposal=True,
            enable_oacd_proposal=True,
        )
    if method == "bvce_lam0":
        return BVCEConfig(
            pmi_lambda=0.0,
            verify_mode="global",
            enable_dsha_proposal=True,
            enable_oacd_proposal=True,
        )
    raise ValueError(f"Unknown BVCE method: {method}")


@torch.inference_mode()
def run_model_lockbox(
    model_key: str,
    methods: list[str],
    out_dir: Path,
    *,
    tables_only: bool = False,
    device: str = "cuda:0",
):
    mname = f"paddleocr_vl{model_key}"
    defaults = {"16": str(REPO_ROOT / "runs/local-model"), "18": "/mnt/g/models/paddleocr-vl-18"}
    mpath = os.getenv(f"OCR_MODEL_PADDLE{model_key}", defaults[model_key])
    print(f"\n==================== RUNNING BVCE ON {mname} ====================", flush=True)
    proc = AutoProcessor.from_pretrained(mpath, local_files_only=True, trust_remote_code=False)
    tok = proc.tokenizer
    model = (
        AutoModelForImageTextToText.from_pretrained(
            mpath,
            local_files_only=True,
            trust_remote_code=False,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .to(device)
        .eval()
        .requires_grad_(False)
    )

    V = model.get_output_embeddings().weight.shape[0]
    mc_mask = build_multichar_mask(tok, V, max_regular_id=100272)
    cont_tbls = build_subword_continuation_tables(tok, V, max_regular_id=100272)
    sv = build_table_struct_vocab(tok, V)
    eos_ids = resolve_eos_ids(model, tok)
    merge_sz = getattr(proc.image_processor, "merge_size", 2)
    size_cfg = dict(proc.image_processor.size, longest_edge=1003520)

    def infer_one(im: Image.Image, prompt: str, task: str, cfg: BVCEConfig, max_new: int):
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": im.convert("RGB")},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        batch = proc.apply_chat_template(
            msgs,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"images_kwargs": {"size": size_cfg}},
        ).to(device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        gids, st = generate_bvce(
            model,
            batch,
            eos_ids,
            mc_mask,
            cfg,
            max_new_tokens=max_new,
            merge_size=merge_sz,
            tokenizer=tok,
            continuation_tables=cont_tbls,
            struct_vocab=sv if task == "table" else None,
            task=task,
        )
        torch.cuda.synchronize()
        return proc.decode(gids, skip_special_tokens=True), len(gids), time.perf_counter() - t0, st

    for mname_cfg in methods:
        cfg = build_bvce_cfg(mname_cfg)
        for sname, mfile in LOCKBOX_SUITES.items():
            sdir = out_dir / sname / mname
            sdir.mkdir(parents=True, exist_ok=True)
            out_p = sdir / f"{mname_cfg}.jsonl"
            recs = load_jsonl(mfile)
            done = {r["sample_id"]: r for r in load_jsonl(out_p)}

            # Both text and formula use the protected DS-DCD+ path.
            reuse_ds = {}
            if tables_only:
                ds_p = sdir / "ds_dcd_plus.jsonl"
                if ds_p.exists():
                    reuse_ds = {r["sample_id"]: r for r in load_jsonl(ds_p)}

            t0_all = time.perf_counter()
            print(
                f"  -> [{mname}/{sname:14s}/{mname_cfg}] n={len(recs)} cached={len(done)}",
                flush=True,
            )
            with out_p.open("a" if done else "w", encoding="utf8") as f:
                for idx, rec in enumerate(recs, 1):
                    sid = rec["sample_id"]
                    if sid in done:
                        continue
                    task = rec.get("task", "text")
                    if tables_only and task != "table" and sid in reuse_ds:
                        row = dict(reuse_ds[sid])
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        done[sid] = row
                        continue
                    im = Image.open((BENCH_ROOT / rec["image"]).resolve())
                    prompt = rec.get("prompt") or "OCR:"
                    max_new = 4096 if task == "table" else (1024 if task == "formula" else 512)
                    pred, ntok, dt, st = infer_one(im, prompt, task, cfg, max_new)
                    row = dict(
                        sample_id=sid,
                        source=rec["source"],
                        quadrant=rec["quadrant"],
                        task=task,
                        pred=pred,
                        n_tokens=ntok,
                        latency_s=round(dt, 4),
                        **st,
                    )
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    done[sid] = row
                    if idx % 50 == 0 or idx == len(recs):
                        print(
                            f"     {idx}/{len(recs)} elapsed={time.perf_counter() - t0_all:.1f}s",
                            flush=True,
                        )

        # Context transfer (unseen families 4..7)
        ct_dir = out_dir / "context_transfer" / mname
        ct_dir.mkdir(parents=True, exist_ok=True)
        ctx_nested, ctx_rowspan = [], []
        for rows_g, imgs_g in chain(quartets(), formula_stress()):
            if rows_g[0]["family"] < 4:
                continue
            if rows_g[0]["kind"] == "nested":
                ctx_nested.extend(zip(rows_g, imgs_g))
            elif rows_g[0]["kind"] == "rowspan":
                ctx_rowspan.extend(zip(rows_g, imgs_g))

        fn_p = ct_dir / f"nested_{mname_cfg}.jsonl"
        done_fn = {r["id"]: r for r in load_jsonl(fn_p)}
        with fn_p.open("a" if done_fn else "w", encoding="utf8") as f:
            for r, im in ctx_nested:
                if r["id"] in done_fn:
                    continue
                pred, ntok, dt, st = infer_one(im, "Formula Recognition:", "formula", cfg, 128)
                row = dict(
                    id=r["id"],
                    family=r["family"],
                    style=r["style"],
                    c=r["c"],
                    x=r["x"],
                    pred=pred,
                    ok=(ctx_event(r, pred) == r["x"]),
                    n_tokens=ntok,
                    latency_s=round(dt, 4),
                    **st,
                )
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                done_fn[r["id"]] = row

        rs_p = ct_dir / f"rowspan_{mname_cfg}.jsonl"
        done_rs = {r["id"]: r for r in load_jsonl(rs_p)}
        with rs_p.open("a" if done_rs else "w", encoding="utf8") as f:
            for r, im in ctx_rowspan:
                if r["id"] in done_rs:
                    continue
                pred, ntok, dt, st = infer_one(im, "Table Recognition:", "table", cfg, 256)
                row = dict(
                    id=r["id"],
                    family=r["family"],
                    style=r["style"],
                    c=r["c"],
                    x=r["x"],
                    pred=pred,
                    ok=(ctx_event(r, pred) == r["x"]),
                    n_tokens=ntok,
                    latency_s=round(dt, 4),
                    **st,
                )
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                done_rs[r["id"]] = row

        sum_p = ct_dir / "summary.json"
        summary = json.loads(sum_p.read_text(encoding="utf8")) if sum_p.exists() else {}
        fn_ok = sum(x["ok"] for x in done_fn.values())
        rs_ok = sum(x["ok"] for x in done_rs.values())
        summary[mname_cfg] = dict(
            nested_ok=fn_ok, nested_n=len(ctx_nested), rowspan_ok=rs_ok, rowspan_n=len(ctx_rowspan)
        )
        sum_p.write_text(json.dumps(summary, indent=2), encoding="utf8")
        print(
            f"  [DONE context_transfer/{mname_cfg}] nested={fn_ok}/{len(ctx_nested)} ({100 * fn_ok / len(ctx_nested):.1f}%) | rowspan={rs_ok}/{len(ctx_rowspan)} ({100 * rs_ok / len(ctx_rowspan):.1f}%)",
            flush=True,
        )


def dataset_bucket(rec: dict) -> tuple[str, str]:
    src = rec["source"]
    task = rec.get("task", "text")
    quad = rec.get("quadrant", "")
    if src in ("omnidocbench_block", "omnidoc_real_plain"):
        return ("OmniDocBench", task)
    if src == "real5_omnidocbench_block":
        return ("Real5-OmniDocBench", task)
    if src == "chaos_bench_block":
        return ("CHAOS", "ocr_faithful")
    if src == "viscgec":
        return ("VisCGEC", "ocr_faithful" if quad == "Q1_faithful" else "ocr_normal")
    if src in ("cf_colspan", "cf_rowspan", "cf_crossrow_lex"):
        return ("Counterfactual-Table", "table")
    return ("Synth-Ctrl", f"{task}_{'faithful' if quad == 'Q1_faithful' else 'normal'}")


def report_dataset_task_tables(out_dir: Path, models: list[str], methods: list[str]):
    all_recs = []
    for sname, mfile in LOCKBOX_SUITES.items():
        for r in load_jsonl(mfile):
            all_recs.append((sname, r))

    buckets = collections.defaultdict(list)
    for _, r in all_recs:
        buckets[dataset_bucket(r)].append(r)

    order = [
        ("OmniDocBench", "table"),
        ("OmniDocBench", "formula"),
        ("OmniDocBench", "text"),
        ("Real5-OmniDocBench", "table"),
        ("Real5-OmniDocBench", "formula"),
        ("Real5-OmniDocBench", "text"),
        ("CHAOS", "ocr_faithful"),
        ("VisCGEC", "ocr_faithful"),
        ("VisCGEC", "ocr_normal"),
        ("Counterfactual-Table", "table"),
    ]

    full_summary: dict[str, Any] = {}
    for mkey in models:
        mname = f"paddleocr_vl{mkey}"
        print(
            f"\n==================== UNIFIED DATASET -> TASK -> METRIC: {mname} ====================",
            flush=True,
        )
        preds: dict[str, dict[str, dict]] = {m: {} for m in methods}
        for sname in LOCKBOX_SUITES:
            for m in methods:
                p = out_dir / sname / mname / f"{m}.jsonl"
                if p.exists():
                    for r in load_jsonl(p):
                        preds[m][r["sample_id"]] = r

        teds_cache: dict[tuple[str, str], tuple[float, float]] = {}

        def get_teds(sid: str, gt: str, pr: str) -> tuple[float, float]:
            k = (sid, pr)
            if k not in teds_cache:
                teds_cache[k] = compute_teds(gt, pr)
            return teds_cache[k]

        model_res: dict[str, Any] = {}
        for bkey in order:
            ds_name, task_name = bkey
            recs = buckets[bkey]
            if not recs or not all(r["sample_id"] in preds.get("baseline", {}) for r in recs):
                print(f"Skipping {bkey}: missing records or baseline predictions", flush=True)
                continue
            print(f"\n[{ds_name}] -> Task={task_name} (n={len(recs)})", flush=True)
            b_res = {}
            for m in methods:
                if not all(r["sample_id"] in preds[m] for r in recs):
                    continue
                lat_b = (
                    sum(preds["baseline"][r["sample_id"]].get("latency_s", 0.0) for r in recs)
                    if "baseline" in preds
                    else 1.0
                )
                lat_m = sum(preds[m][r["sample_id"]].get("latency_s", 0.0) for r in recs)
                lat_r = lat_m / max(lat_b, 1e-6)
                if task_name == "table":
                    ts, ss, tsp, ssp = [], [], [], []
                    sw = sl = 0
                    g_t = collections.defaultdict(lambda: [0.0, 0.0])
                    g_s = collections.defaultdict(lambda: [0.0, 0.0])
                    g_sps = collections.defaultdict(lambda: [0.0, 0.0])
                    for r in recs:
                        sid = r["sample_id"]
                        t, s = get_teds(sid, r["gt"], preds[m][sid]["pred"])
                        tb, sb = get_teds(sid, r["gt"], preds["baseline"][sid]["pred"])
                        ts.append(t)
                        ss.append(s)
                        if s > sb + 1e-6:
                            sw += 1
                        elif s < sb - 1e-6:
                            sl += 1
                        g_t[r["group_id"]][0] += 100.0 * (t - tb)
                        g_t[r["group_id"]][1] += 1.0
                        g_s[r["group_id"]][0] += 100.0 * (s - sb)
                        g_s[r["group_id"]][1] += 1.0
                        if ("colspan" in r["gt"]) or ("rowspan" in r["gt"]):
                            tsp.append(t)
                            ssp.append(s)
                            g_sps[r["group_id"]][0] += 100.0 * (s - sb)
                            g_sps[r["group_id"]][1] += 1.0
                    pt_t, lo_t, hi_t = cluster_bootstrap_diff({k: tuple(v) for k, v in g_t.items()})
                    pt_s, lo_s, hi_s = cluster_bootstrap_diff({k: tuple(v) for k, v in g_s.items()})
                    sp_str = ""
                    sp_ci = None
                    if tsp:
                        pt_sp, lo_sp, hi_sp = cluster_bootstrap_diff(
                            {k: tuple(v) for k, v in g_sps.items()}
                        )
                        sp_ci = [round(pt_sp, 2), round(lo_sp, 2), round(hi_sp, 2)]
                        sp_str = f" | span({len(tsp)}): {100 * sum(tsp) / len(tsp):.2f}/{100 * sum(ssp) / len(ssp):.2f} ciS={sp_ci}"
                    print(
                        f"  {m:12s} | TEDS={100 * sum(ts) / len(ts):6.2f} ({pt_t:+.2f} [{lo_t:+.2f},{hi_t:+.2f}]) "
                        f"TEDS-S={100 * sum(ss) / len(ss):6.2f} ({pt_s:+.2f} [{lo_s:+.2f},{hi_s:+.2f}]) W/L={sw:2d}/{sl:2d} lat={lat_r:.3f}x{sp_str}",
                        flush=True,
                    )
                    b_res[m] = dict(
                        teds=round(100 * sum(ts) / len(ts), 2),
                        teds_s=round(100 * sum(ss) / len(ss), 2),
                        delta_teds_ci=[round(pt_t, 2), round(lo_t, 2), round(hi_t, 2)],
                        delta_teds_s_ci=[round(pt_s, 2), round(lo_s, 2), round(hi_s, 2)],
                        struct_win=sw,
                        struct_loss=sl,
                        lat_ratio=round(lat_r, 3),
                        span_teds=round(100 * sum(tsp) / len(tsp), 2) if tsp else None,
                        span_teds_s=round(100 * sum(ssp) / len(ssp), 2) if ssp else None,
                        span_delta_s_ci=sp_ci,
                    )
                elif task_name == "formula":
                    ccs, exs = [], []
                    g_f = collections.defaultdict(lambda: [0.0, 0.0])
                    for r in recs:
                        sid = r["sample_id"]
                        c = formula_canon_cer(r["gt"], preds[m][sid]["pred"])
                        cb = formula_canon_cer(r["gt"], preds["baseline"][sid]["pred"])
                        ccs.append(c)
                        exs.append(int(formula_canon_exact(r["gt"], preds[m][sid]["pred"])))
                        g_f[r["group_id"]][0] += c - cb
                        g_f[r["group_id"]][1] += 1.0
                    pt, lo, hi = cluster_bootstrap_diff({k: tuple(v) for k, v in g_f.items()})
                    print(
                        f"  {m:12s} | Canon-CER={sum(ccs) / len(ccs):.4f} ({pt:+.4f} [{lo:+.4f},{hi:+.4f}]) Exact={sum(exs)}/{len(recs)} ({100 * sum(exs) / len(recs):.1f}%) lat={lat_r:.3f}x",
                        flush=True,
                    )
                    b_res[m] = dict(
                        canon_cer=round(sum(ccs) / len(ccs), 4),
                        exact=sum(exs),
                        n=len(recs),
                        delta_ci=[round(pt, 4), round(lo, 4), round(hi, 4)],
                        lat_ratio=round(lat_r, 3),
                    )
                elif task_name == "ocr_faithful":
                    ns_t = nf_t = 0
                    g_q = collections.defaultdict(lambda: [0.0, 0.0])
                    for r in recs:
                        sid = r["sample_id"]
                        ns, nf, _ = em.score_q1_spans(r, preds[m][sid]["pred"])
                        _, nfb, _ = em.score_q1_spans(r, preds["baseline"][sid]["pred"])
                        ns_t += ns
                        nf_t += nf
                        g_q[r["group_id"]][0] += 100.0 * (nf - nfb)
                        g_q[r["group_id"]][1] += float(ns)
                    pt, lo, hi = cluster_bootstrap_diff({k: tuple(v) for k, v in g_q.items()})
                    print(
                        f"  {m:12s} | Faithful-Recall={100 * nf_t / ns_t:5.2f}% ({nf_t}/{ns_t}) ({pt:+.2f} [{lo:+.2f},{hi:+.2f}]) lat={lat_r:.3f}x",
                        flush=True,
                    )
                    b_res[m] = dict(
                        recall=round(100 * nf_t / ns_t, 2),
                        faithful=nf_t,
                        spans=ns_t,
                        delta_ci=[round(pt, 2), round(lo, 2), round(hi, 2)],
                        lat_ratio=round(lat_r, 3),
                    )
                else:
                    cers = []
                    g_c = collections.defaultdict(lambda: [0.0, 0.0])
                    for r in recs:
                        sid = r["sample_id"]
                        c = em.cer(r["gt"], preds[m][sid]["pred"], r.get("lang", "en"), task="text")
                        cb = em.cer(
                            r["gt"],
                            preds["baseline"][sid]["pred"],
                            r.get("lang", "en"),
                            task="text",
                        )
                        cers.append(c)
                        g_c[r["group_id"]][0] += c - cb
                        g_c[r["group_id"]][1] += 1.0
                    pt, lo, hi = cluster_bootstrap_diff({k: tuple(v) for k, v in g_c.items()})
                    print(
                        f"  {m:12s} | CER={sum(cers) / len(cers):.4f} ({pt:+.4f} [{lo:+.4f},{hi:+.4f}]) lat={lat_r:.3f}x",
                        flush=True,
                    )
                    b_res[m] = dict(
                        cer=round(sum(cers) / len(cers), 4),
                        delta_ci=[round(pt, 4), round(lo, 4), round(hi, 4)],
                        lat_ratio=round(lat_r, 3),
                    )
            model_res[f"{ds_name}::{task_name}"] = b_res

        ct_p = out_dir / "context_transfer" / mname / "summary.json"
        if ct_p.exists():
            ct = json.loads(ct_p.read_text(encoding="utf8"))
            print(
                "\n[Context-Transfer (Unseen Families 4-7)] -> formula_nested (n=128) & table_rowspan (n=32)",
                flush=True,
            )
            for m in methods:
                if m in ct:
                    v = ct[m]
                    print(
                        f"  {m:12s} | Formula-Nested={v['nested_ok']}/{v['nested_n']} ({100 * v['nested_ok'] / v['nested_n']:.1f}%) | Table-Rowspan={v['rowspan_ok']}/{v['rowspan_n']} ({100 * v['rowspan_ok'] / v['rowspan_n']:.1f}%)",
                        flush=True,
                    )
            model_res["Context-Transfer"] = ct
        full_summary[mname] = model_res

    (out_dir / "bvce_unified_report.json").write_text(
        json.dumps(full_summary, ensure_ascii=False, indent=2), encoding="utf8"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=str, default="18,16")
    ap.add_argument("--methods", type=str, default="bvce")
    ap.add_argument(
        "--report-methods", type=str, default="baseline,hncd_v2_lex,oacd_mean,ds_dcd_plus,bvce"
    )
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs/ds_dcd_lockbox")
    ap.add_argument("--tables-only", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    models = [x.strip() for x in args.models.split(",") if x.strip()]
    run_methods = [x.strip() for x in args.methods.split(",") if x.strip()]
    rep_methods = [x.strip() for x in args.report_methods.split(",") if x.strip()]
    if "baseline" not in rep_methods:
        rep_methods.insert(0, "baseline")
    if not args.report_only:
        rep_methods.extend(m for m in run_methods if m not in rep_methods)

    for manifest in LOCKBOX_SUITES.values():
        if not manifest.is_file():
            raise FileNotFoundError(manifest)
    if not args.report_only:
        for mkey in models:
            run_model_lockbox(
                mkey, run_methods, args.out_dir, tables_only=args.tables_only, device=args.device
            )
            torch.cuda.empty_cache()
    report_dataset_task_tables(args.out_dir, models, rep_methods)


if __name__ == "__main__":
    main()

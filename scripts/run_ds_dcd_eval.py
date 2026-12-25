#!/usr/bin/env python3
"""Production frozen-hyperparameter evaluator for DS-DCD vs Baseline / HNCD v2 / OACD-Mean.

Supports:
- Any 4-quadrant / table / formula manifest JSONL with expanded token budgets
  (default: table=4096, formula=1024, text=512).
- Context transfer suite (context_v1 unseen transfer families 4..7: 128 nested formulas + 32 rowspan tables).
- Group-clustered bootstrap (10,000 resamples) 95% confidence intervals across OCR, Table, and Formula.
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

import eval_mini_suite as em
from ocr_mech.data.context_pairs import formula_stress, quartets
from ocr_mech.interventions.dual_channel import DualChannelConfig, generate_dual_channel
from ocr_mech.interventions.spatial_contrast import (
    build_multichar_mask,
    build_subword_continuation_tables,
    build_table_struct_vocab,
    generate_hncd,
    resolve_eos_ids,
)
from ocr_mech.metrics.context import event as ctx_event
from ocr_mech.metrics.formula_metrics import formula_canon_cer, formula_canon_exact
from ocr_mech.metrics.table_teds import compute_teds

BENCH_ROOT = REPO_ROOT / "data" / "benchmarks"


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf8") if line.strip()]


def cluster_bootstrap_diff(
    group_deltas: dict[str, tuple[float, float]],
    n_boot: int = 10000,
    seed: int = 20261225,
) -> tuple[float, float, float]:
    """Compute point estimate and 95% percentile CI for ratio delta sum(num)/sum(den) clustered by group."""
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


def compute_detailed_scorecard(
    manifest_path: Path,
    pred_path: Path,
    base_path: Path | None = None,
    n_boot: int = 10000,
) -> dict[str, Any]:
    sc = em.evaluate(manifest_path, pred_path, base_path)
    records = load_jsonl(manifest_path)
    preds = {r["sample_id"]: r for r in load_jsonl(pred_path)}
    base = {r["sample_id"]: r for r in load_jsonl(base_path)} if base_path else None

    # Detailed Formula metrics (clear vs degraded)
    frm_all: list[dict] = []
    tbl_all: list[dict] = []
    for rec in records:
        sid = rec["sample_id"]
        if sid not in preds:
            continue
        p = preds[sid]["pred"]
        b = base[sid]["pred"] if (base and sid in base) else None
        task = rec.get("task", "text")
        if task == "formula" and rec.get("gt"):
            cc = formula_canon_cer(rec["gt"], p)
            rc = em.cer(rec["gt"], p, "en", task="formula")
            ex = int(formula_canon_exact(rec["gt"], p))
            bc = formula_canon_cer(rec["gt"], b) if b is not None else None
            frm_all.append(dict(
                sid=sid, group_id=rec["group_id"], quad=rec["quadrant"],
                canon_cer=cc, raw_cer=rc, exact=ex, base_canon_cer=bc,
            ))
        elif task == "table" and rec.get("gt"):
            t, s = compute_teds(rec["gt"], p)
            bt, bs = compute_teds(rec["gt"], b) if b is not None else (None, None)
            has_span = ("colspan" in rec["gt"]) or ("rowspan" in rec["gt"])
            tbl_all.append(dict(
                sid=sid, group_id=rec["group_id"], quad=rec["quadrant"], source=rec["source"],
                has_span=has_span, teds=t, tedss=s, base_teds=bt, base_tedss=bs,
            ))

    def agg_frm(items: list[dict]) -> dict[str, Any]:
        if not items:
            return {"n": 0}
        out = {
            "n": len(items),
            "mean_canon_cer": round(sum(x["canon_cer"] for x in items) / len(items), 4),
            "mean_raw_cer": round(sum(x["raw_cer"] for x in items) / len(items), 4),
            "canon_exact": sum(x["exact"] for x in items),
        }
        if base is not None:
            out["win"] = sum(x["canon_cer"] < x["base_canon_cer"] - 1e-6 for x in items)
            out["tie"] = sum(abs(x["canon_cer"] - x["base_canon_cer"]) <= 1e-6 for x in items)
            out["loss"] = sum(x["canon_cer"] > x["base_canon_cer"] + 1e-6 for x in items)
            g = collections.defaultdict(lambda: [0.0, 0.0])
            for x in items:
                g[x["group_id"]][0] += (x["canon_cer"] - x["base_canon_cer"])
                g[x["group_id"]][1] += 1.0
            pt, lo, hi = cluster_bootstrap_diff({k: tuple(v) for k, v in g.items()}, n_boot=n_boot)
            out["delta_canon_cer_ci95"] = [round(pt, 4), round(lo, 4), round(hi, 4)]
        return out

    sc["Q_formula"] = {
        "total": agg_frm(frm_all),
        "clear": agg_frm([x for x in frm_all if x["quad"] == "Q2_normal_clear"]),
        "degraded": agg_frm([x for x in frm_all if x["quad"] == "Q3_degraded_normal"]),
    }

    if tbl_all:
        def agg_tbl_sub(items: list[dict]) -> dict[str, Any]:
            if not items:
                return {"n": 0}
            out = {
                "n": len(items),
                "mean_teds": round(100.0 * sum(x["teds"] for x in items) / len(items), 2),
                "mean_teds_s": round(100.0 * sum(x["tedss"] for x in items) / len(items), 2),
                "exact_struct": sum(x["tedss"] > 0.9999 for x in items),
            }
            if base is not None:
                out["struct_win"] = sum(x["tedss"] > x["base_tedss"] + 1e-6 for x in items)
                out["struct_loss"] = sum(x["tedss"] < x["base_tedss"] - 1e-6 for x in items)
                g_t = collections.defaultdict(lambda: [0.0, 0.0])
                g_s = collections.defaultdict(lambda: [0.0, 0.0])
                for x in items:
                    g_t[x["group_id"]][0] += 100.0 * (x["teds"] - x["base_teds"])
                    g_t[x["group_id"]][1] += 1.0
                    g_s[x["group_id"]][0] += 100.0 * (x["tedss"] - x["base_tedss"])
                    g_s[x["group_id"]][1] += 1.0
                pt_t, lo_t, hi_t = cluster_bootstrap_diff({k: tuple(v) for k, v in g_t.items()}, n_boot=n_boot)
                pt_s, lo_s, hi_s = cluster_bootstrap_diff({k: tuple(v) for k, v in g_s.items()}, n_boot=n_boot)
                out["delta_teds_ci95"] = [round(pt_t, 2), round(lo_t, 2), round(hi_t, 2)]
                out["delta_teds_s_ci95"] = [round(pt_s, 2), round(lo_s, 2), round(hi_s, 2)]
            return out

        sc["Q_table_detail"] = {
            "total": agg_tbl_sub(tbl_all),
            "with_span": agg_tbl_sub([x for x in tbl_all if x["has_span"]]),
            "clear": agg_tbl_sub([x for x in tbl_all if x["quad"] == "Q2_normal_clear"]),
            "degraded_real5": agg_tbl_sub([x for x in tbl_all if x["source"] == "real5_omnidocbench_block"]),
        }

    # Bootstrap CI for Q1 Faithful Recall
    if base is not None:
        g_q1 = collections.defaultdict(lambda: [0.0, 0.0])
        g_ch = collections.defaultdict(lambda: [0.0, 0.0])
        for rec in records:
            if rec["quadrant"] != "Q1_faithful":
                continue
            sid = rec["sample_id"]
            if sid not in preds or sid not in base:
                continue
            ns, nf_new, _ = em.score_q1_spans(rec, preds[sid]["pred"])
            _, nf_base, _ = em.score_q1_spans(rec, base[sid]["pred"])
            g_q1[rec["group_id"]][0] += 100.0 * (nf_new - nf_base)
            g_q1[rec["group_id"]][1] += float(ns)
            if rec["source"] == "chaos_bench_block":
                g_ch[rec["group_id"]][0] += 100.0 * (nf_new - nf_base)
                g_ch[rec["group_id"]][1] += float(ns)
        if g_q1:
            pt, lo, hi = cluster_bootstrap_diff({k: tuple(v) for k, v in g_q1.items()}, n_boot=n_boot)
            sc["Q1_faithful"]["total"]["delta_recall_ci95"] = [round(pt, 2), round(lo, 2), round(hi, 2)]
        if g_ch:
            pt, lo, hi = cluster_bootstrap_diff({k: tuple(v) for k, v in g_ch.items()}, n_boot=n_boot)
            sc["Q1_faithful"]["by_source"]["chaos_bench_block"]["delta_recall_ci95"] = [round(pt, 2), round(lo, 2), round(hi, 2)]

    return sc


def build_method_spec(name: str, dsha_scope: str = "non_lexical", dsha_min_ite: float = 1.5, mv_gate_tau: float = -1.5):
    if name == "baseline":
        return ("dc", DualChannelConfig(dsha_enabled=False, lex_enabled=False))
    if name == "hncd_v2_lex":
        return ("hncd", dict(
            alpha=2.2, eps=2e-4, reference_mode="horizontal", top_k=16, min_prob=8e-4,
            max_gain_clip=5.0, non_expanding_bpe=True, preserve_leading_space=True,
            block_midword_space=True, verify_prefix_split=True,
        ))
    if name == "oacd_mean":
        return ("oacd_mean", dict(
            alpha=2.2, eps=2e-4, reference_mode="horizontal", top_k=16, min_prob=8e-4,
            max_gain_clip=5.0, non_expanding_bpe=True, preserve_leading_space=True,
            block_midword_space=True, verify_prefix_split=True,
            struct_mode="mean", alpha_struct=1.5, eps_struct=0.02,
            min_prob_struct=0.005, rel_plausibility_struct=0.10,
        ))
    if name == "ds_dcd":
        return ("dc", DualChannelConfig(
            dsha_enabled=True, dsha_cut_layer=None, dsha_cut_ratio=2.0 / 3.0,
            dsha_window=4, dsha_beta=0.5, dsha_min_prob=0.005,
            dsha_min_ite=dsha_min_ite, dsha_scope=dsha_scope,
            dsha_require_span_repeat=False, dsha_protect_layout_anchors=False,
            lex_enabled=True, alpha_lex=2.2, eps_lex=2e-4,
            mv_verify_enabled=True, mv_gate_tau=mv_gate_tau,
            protect_latex_commands=True,
        ))
    if name == "ds_dcd_plus":
        return ("dc", DualChannelConfig(
            dsha_enabled=True, dsha_cut_layer=None, dsha_cut_ratio=2.0 / 3.0,
            dsha_window=4, dsha_beta=0.5, dsha_min_prob=0.005,
            dsha_min_ite=dsha_min_ite, dsha_scope=dsha_scope,
            dsha_require_span_repeat=True, dsha_protect_layout_anchors=True,
            lex_enabled=True, alpha_lex=2.2, eps_lex=2e-4,
            mv_verify_enabled=True, mv_gate_tau=mv_gate_tau,
            protect_latex_commands=True,
        ))
    raise ValueError(f"Unknown method: {name}")


@torch.inference_mode()
def evaluate_suite(
    model_name: str,
    model_path: str,
    suite_name: str,
    manifest_path: Path | None,
    out_dir: Path,
    methods: list[str],
    *,
    dsha_scope: str = "non_lexical",
    dsha_min_ite: float = 1.5,
    mv_gate_tau: float = -1.5,
    table_max_tokens: int = 4096,
    formula_max_tokens: int = 1024,
    text_max_tokens: int = 512,
    device: str = "cuda:0",
):
    print(f"\n==================== [{model_name}] SUITE={suite_name} ====================", flush=True)
    proc = AutoProcessor.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    tok = proc.tokenizer
    model = AutoModelForImageTextToText.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=False,
        dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to(device).eval()

    V = model.get_output_embeddings().weight.shape[0]
    mc_mask = build_multichar_mask(tok, V, max_regular_id=100272)
    cont_tbls = build_subword_continuation_tables(tok, V, max_regular_id=100272)
    struct_vocab = build_table_struct_vocab(tok, V)
    eos_ids = resolve_eos_ids(model, tok)
    merge_sz = getattr(proc.image_processor, "merge_size", 2)
    size_cfg = dict(proc.image_processor.size, longest_edge=1003520)

    suite_dir = out_dir / suite_name / model_name
    suite_dir.mkdir(parents=True, exist_ok=True)

    def run_single(img_pil: Image.Image, prompt: str, task: str, method_name: str, max_new: int):
        kind, spec = build_method_spec(method_name, dsha_scope=dsha_scope, dsha_min_ite=dsha_min_ite, mv_gate_tau=mv_gate_tau)
        msgs = [{"role": "user", "content": [{"type": "image", "image": img_pil.convert("RGB")}, {"type": "text", "text": prompt}]}]
        batch = proc.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
            processor_kwargs={"images_kwargs": {"size": size_cfg}},
        ).to(device)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        if kind == "dc":
            gids, st = generate_dual_channel(
                model, batch, eos_ids, mc_mask, spec,
                max_new_tokens=max_new, merge_size=merge_sz, tokenizer=tok,
                continuation_tables=cont_tbls, struct_vocab=struct_vocab if task == "table" else None,
                task=task,
            )
        else:
            kw = dict(spec)
            if kind == "oacd_mean" and task == "table":
                kw["struct_vocab"] = struct_vocab
            else:
                kw.pop("struct_mode", None)
                kw.pop("alpha_struct", None)
                kw.pop("eps_struct", None)
                kw.pop("min_prob_struct", None)
                kw.pop("rel_plausibility_struct", None)
            gids, n_chg = generate_hncd(
                model, batch, eos_ids, mc_mask, max_new_tokens=max_new, merge_size=merge_sz,
                continuation_tables=cont_tbls, tokenizer=tok, **kw,
            )
            st = {"triggers": n_chg}
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        return proc.decode(gids, skip_special_tokens=True), len(gids), time.perf_counter() - t0, st

    if suite_name == "context_transfer":
        # Unseen transfer families 4..7 (128 nested formulas + 32 rowspan tables)
        ctx_nested, ctx_rowspan = [], []
        for rows_g, imgs_g in chain(quartets(), formula_stress()):
            if rows_g[0]["family"] < 4:
                continue
            if rows_g[0]["kind"] == "nested":
                ctx_nested.extend(zip(rows_g, imgs_g))
            elif rows_g[0]["kind"] == "rowspan":
                ctx_rowspan.extend(zip(rows_g, imgs_g))
        summary_p = suite_dir / "summary.json"
        summary = json.loads(summary_p.read_text(encoding="utf8")) if summary_p.exists() else {}
        for mname in methods:
            fn_p = suite_dir / f"nested_{mname}.jsonl"
            done_fn = {r["id"]: r for r in load_jsonl(fn_p)}
            with fn_p.open("a" if done_fn else "w", encoding="utf8") as f:
                for r, im in ctx_nested:
                    if r["id"] in done_fn:
                        continue
                    pred, ntok, dt, st = run_single(im, "Formula Recognition:", "formula", mname, 128)
                    row = dict(id=r["id"], family=r["family"], style=r["style"], c=r["c"], x=r["x"], pred=pred, ok=(ctx_event(r, pred) == r["x"]), n_tokens=ntok, latency_s=round(dt, 4), **st)
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    done_fn[r["id"]] = row
            rs_p = suite_dir / f"rowspan_{mname}.jsonl"
            done_rs = {r["id"]: r for r in load_jsonl(rs_p)}
            with rs_p.open("a" if done_rs else "w", encoding="utf8") as f:
                for r, im in ctx_rowspan:
                    if r["id"] in done_rs:
                        continue
                    pred, ntok, dt, st = run_single(im, "Table Recognition:", "table", mname, 256)
                    row = dict(id=r["id"], family=r["family"], style=r["style"], c=r["c"], x=r["x"], pred=pred, ok=(ctx_event(r, pred) == r["x"]), n_tokens=ntok, latency_s=round(dt, 4), **st)
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    done_rs[r["id"]] = row
            fn_ok = sum(x["ok"] for x in done_fn.values())
            rs_ok = sum(x["ok"] for x in done_rs.values())
            summary[mname] = dict(nested_ok=fn_ok, nested_n=len(ctx_nested), rowspan_ok=rs_ok, rowspan_n=len(ctx_rowspan))
            print(f"  [{mname:12s}] transfer_nested={fn_ok}/{len(ctx_nested)} ({100*fn_ok/len(ctx_nested):.1f}%) | transfer_rowspan={rs_ok}/{len(ctx_rowspan)} ({100*rs_ok/len(ctx_rowspan):.1f}%)", flush=True)
        (suite_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    else:
        assert manifest_path is not None
        records = load_jsonl(manifest_path)
        for mname in methods:
            out_p = suite_dir / f"{mname}.jsonl"
            done_ids = {r["sample_id"] for r in load_jsonl(out_p)}
            mode = "a" if (out_p.exists() and done_ids) else "w"
            t0_all = time.perf_counter()
            print(f"  -> [{model_name}/{mname}] n={len(records)} cached={len(done_ids)}", flush=True)
            with out_p.open(mode, encoding="utf8") as f:
                for idx, rec in enumerate(records, 1):
                    sid = rec["sample_id"]
                    if sid in done_ids:
                        continue
                    im = Image.open((BENCH_ROOT / rec["image"]).resolve())
                    task = rec.get("task", "text")
                    prompt = rec.get("prompt") or "OCR:"
                    max_new = table_max_tokens if task == "table" else (formula_max_tokens if task == "formula" else text_max_tokens)
                    pred, ntok, dt, st = run_single(im, prompt, task, mname, max_new)
                    row = dict(sample_id=sid, source=rec["source"], quadrant=rec["quadrant"], task=task, pred=pred, n_tokens=ntok, latency_s=round(dt, 4), **st)
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    if idx % 50 == 0 or idx == len(records):
                        print(f"     {idx}/{len(records)} elapsed={time.perf_counter()-t0_all:.1f}s", flush=True)

            base_p = suite_dir / "baseline.jsonl"
            ref_base = base_p if (mname != "baseline" and base_p.exists()) else None
            sc = compute_detailed_scorecard(manifest_path, out_p, ref_base)
            out_p.with_suffix(".score.json").write_text(json.dumps(sc, ensure_ascii=False, indent=2), encoding="utf8")
            tbl = sc.get("Q_table_detail", {}).get("total", {})
            frm = sc.get("Q_formula", {}).get("total", {})
            q1 = sc["Q1_faithful"]["total"]
            q2 = sc["Q2_normal_clear"]["total"]
            q3 = sc["Q3_degraded_normal"]["total"]
            lat = sc["Q4_efficiency"].get("latency_ratio_vs_base") or 1.0
            print(
                f"  [DONE {mname:11s}] Q1={q1['faithful_recall']*100:5.2f}% | Q2={q2['mean_cer']:.4f} Q3={q3['mean_cer']:.4f} | "
                f"TBL={tbl.get('mean_teds','-')}/{tbl.get('mean_teds_s','-')} | "
                f"FRM_can={frm.get('mean_canon_cer','-')} ({frm.get('canon_exact','-')}/{frm.get('n',0)}) | lat={lat:.3f}x",
                flush=True,
            )

    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=str, default="18,16")
    ap.add_argument("--suites", type=str, default="mini_lock,cf_lock,real_lock,context_transfer,virgin_lock")
    ap.add_argument("--methods", type=str, default="baseline,hncd_v2_lex,oacd_mean,ds_dcd")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs" / "ds_dcd_lockbox")
    ap.add_argument("--dsha-scope", type=str, default="non_lexical")
    ap.add_argument("--dsha-min-ite", type=float, default=1.5)
    ap.add_argument("--mv-gate-tau", type=float, default=-1.5)
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    model_map = {
        "18": ("paddleocr_vl18", os.environ.get("OCR_MODEL_PADDLE18", "/mnt/g/models/paddleocr-vl-18")),
        "16": ("paddleocr_vl16", os.environ.get("OCR_MODEL_PADDLE16", str(REPO_ROOT / "runs" / "local-model"))),
    }
    suite_map = {
        "mini_lock": BENCH_ROOT / "mini_suite" / "mini_paddle_lock.jsonl",
        "cf_lock": BENCH_ROOT / "table_struct" / "cf_table_lock.jsonl",
        "real_lock": BENCH_ROOT / "table_struct" / "real_table_lock.jsonl",
        "virgin_lock": BENCH_ROOT / "full_suite" / "virgin_tri_task_lock.jsonl",
        "virgin_lock_v2": BENCH_ROOT / "full_suite" / "virgin_tri_task_lock_v2.jsonl",
        "context_transfer": None,
    }
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    for mkey in [x.strip() for x in args.models.split(",") if x.strip()]:
        mname, mpath = model_map[mkey]
        for sname in [x.strip() for x in args.suites.split(",") if x.strip()]:
            evaluate_suite(
                mname, mpath, sname, suite_map[sname], args.out_dir, methods,
                dsha_scope=args.dsha_scope, dsha_min_ite=args.dsha_min_ite, mv_gate_tau=args.mv_gate_tau,
                device=args.device,
            )


if __name__ == "__main__":
    main()

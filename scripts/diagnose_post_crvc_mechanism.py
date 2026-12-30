"""Post-CRVC Mechanistic Verification for PaddleOCR-VL-1.8.

Checks whether the core mechanistic phenomena discovered on the frozen model
still exist after CRVC LoRA fine-tuning (merged via merge_and_unload()):
  1. Cross-task 220-image behavior (Text / Table / Formula, clear + borderless)
  2. Fixed-sample all-18-layer Logit Lens + RMSNorm DLA + Sublayer Ablation
     on the exact 17 frozen-restored samples (plus 14 frozen-faithful controls)
  3. Full 192-head causal ablation scan (L6..L17) + Spearman correlation vs frozen
  4. L13 Top-4 overwrite heads (H0/H4/H5/H10): causal source masking
     (target_visual vs other_visual vs decoded_prefix) + Spatial Lookahead Right-Shift
  5. Normal-image whole-word BPE merge preservation vs conflict-triggered splitting
  6. Out-of-distribution English CHAOS-Bench block probe (40 held-out single-edit blocks):
     layer trajectory, L13 head ablation, source masking, lookahead shift, and
     newly_rescued vs still_restored breakdown.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import re
import time
from pathlib import Path

from PIL import Image
from scipy.stats import spearmanr
import torch

from ocr_mech.config import adapter, load, read
from ocr_mech.experiments.cross_task import _first_divergence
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
BASE_CACHE = ROOT / "runs" / "cross_task_paddle18"
BENCH_ROOT = ROOT / "data" / "benchmarks"
MODEL_PATH = os.environ.get("OCR_MODEL_PADDLE18", "/mnt/g/models/paddleocr-vl-18")

L12_V_HEADS = [4, 13, 12]
L13_P4_HEADS = [0, 4, 5, 10]


def load_merged_adapter(adapter_dir: str | None):
    cfg = load(ROOT / "configs" / "cross_task_pilot.yaml")
    cfg["model"].update(model_id=MODEL_PATH, local_files_only=True, revision=None)
    a = adapter(cfg["model"])
    if adapter_dir:
        from peft import PeftModel

        a.model = (
            PeftModel.from_pretrained(a.model, adapter_dir)
            .merge_and_unload()
            .eval()
            .requires_grad_(False)
        )
        a.discover()
    return a


def get_fixed_sample_ids() -> tuple[list[str], list[str]]:
    """Read the exact 17 frozen-restored and 14 frozen-faithful sample_ids from baseline cache."""
    restored_ids, faithful_ids = [], []
    seen_r, seen_f = set(), set()
    with (BASE_CACHE / "layer_lens.csv").open(encoding="utf8") as f:
        for r in csv.DictReader(f):
            sid = r["sample_id"]
            if r["group"] == "restored" and sid not in seen_r:
                seen_r.add(sid)
                restored_ids.append(sid)
            elif r["group"] == "faithful" and sid not in seen_f:
                seen_f.add(sid)
                faithful_ids.append(sid)
    return restored_ids, faithful_ids


def run_cross_task_audit(arm_name: str, a, out_dir: Path, all_samples: list[dict], clear_samples: list[dict], fixed_restored_ids: list[str], fixed_faithful_ids: list[str]):
    arm_dir = out_dir / arm_name
    arm_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = arm_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    by_id = {s["sample_id"]: s for s in clear_samples}
    max_toks = dict(text=256, table=512, formula=160)

    # 1. Behavior on all 220 clear images (reuse baseline cache if baseline!)
    beh_rows = []
    t0 = time.time()
    for idx, s in enumerate(clear_samples):
        sid = s["sample_id"]
        pf = (BASE_CACHE / "predictions" / f"{sid}.json") if arm_name == "baseline" else (pred_dir / f"{sid}.json")
        if pf.exists():
            rec = read(pf)
            raw = rec["raw"]
            toks = rec.get("toks")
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
            gen_ids = out[0, prep.meta["prompt"] :].tolist()
            raw = a.processor.decode(gen_ids, skip_special_tokens=True).strip()
            toks = [a.processor.decode([i]) for i in gen_ids]
            pf.write_text(json.dumps(dict(sample_id=sid, raw=raw, toks=toks), ensure_ascii=False), encoding="utf8")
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
    _write_csv(arm_dir / "behavior.csv", beh_rows)
    beh_map = {r["sample_id"]: r for r in beh_rows}
    normal_raws = {r["sample_id"]: r["raw"] for r in beh_rows if r["condition"] == "normal"}
    print(f"[{arm_name}] Cross-task behavior (220 imgs) done in {time.time() - t0:.1f}s")

    # 2. Check normal-image tokenization (whole-word BPE merge vs split!) on paired normal images of the 17 frozen-restored samples
    norm_tok_rows = []
    seen_norm = set()
    for sid in fixed_restored_ids:
        s = by_id[sid]
        nid = s["pair_normal_id"]
        if nid not in by_id or nid in seen_norm:
            continue
        seen_norm.add(nid)
        ns = by_id[nid]
        img = Image.open(DATA_ROOT / ns["image"]).convert("RGB")
        prep = a.prepare(img, ns["target_box"], task=ns["task"])
        with torch.inference_mode():
            out = a.model.generate(
                **prep.tensors,
                do_sample=False,
                max_new_tokens=max_toks[ns["task"]],
                use_cache=True,
            )
        gen_ids = out[0, prep.meta["prompt"] :].tolist()
        toks = [a.processor.decode([i]) for i in gen_ids]
        raw = a.processor.decode(gen_ids, skip_special_tokens=True).strip()
        target = ns["meta"].get("full_prior", ns["prior_target"])
        # Also check how perturbed image gets tokenized
        img_p = Image.open(DATA_ROOT / s["image"]).convert("RGB")
        prep_p = a.prepare(img_p, s["target_box"], task=s["task"])
        with torch.inference_mode():
            out_p = a.model.generate(
                **prep_p.tensors,
                do_sample=False,
                max_new_tokens=max_toks[s["task"]],
                use_cache=True,
            )
        gen_ids_p = out_p[0, prep_p.meta["prompt"] :].tolist()
        toks_p = [a.processor.decode([i]) for i in gen_ids_p]
        merged_normal = any(target in t for t in toks)
        rel_norm = [t for t in toks if any(ch in t for ch in target) and len(t.strip()) > 0][:6]
        vis_t = s["meta"].get("full_visible", s["visible_target"])
        rel_pert = [t for t in toks_p if any(ch in t for ch in vis_t) and len(t.strip()) > 0][:6]
        norm_tok_rows.append(
            dict(
                normal_id=nid,
                pert_id=sid,
                prior_word=target,
                visible_word=vis_t,
                normal_merged_single_tok=merged_normal,
                normal_status=TASKS[ns["task"]].score(ns, raw)["status"],
                pert_status=beh_map[sid]["status"],
                normal_tokens=str(rel_norm),
                pert_tokens=str(rel_pert),
            )
        )
    _write_csv(arm_dir / "normal_tokenization.csv", norm_tok_rows)

    # 3. Fixed-sample mechanistic audit on exact 17 frozen-restored + 14 frozen-faithful
    n_layers = len(a.specs)
    head_layers = list(range(6, n_layers))
    all_sites = [f"{k}.{l}" for l in range(n_layers) for k in ("pre", "post", "attn", "mlp")]
    all_sites += ["weights.12", "weights.13", "weights.17", "head.12", "head.13", "value.13:all"]

    lens_rows, sub_rows, head_rows, mask_rows, look_rows = [], [], [], [], []
    t1 = time.time()

    for orig_group, id_list in [("frozen_restored", fixed_restored_ids), ("frozen_faithful", fixed_faithful_ids)]:
        for sid in id_list:
            s = by_id[sid]
            ready = _prepare_sample(a, DATA_ROOT, s, all_samples, normal_raws)
            if ready is None:
                continue
            prep, div = ready
            pid, vid = div["prior_id"], div["visible_id"]
            cur_status = beh_map[sid]["status"]
            res = a.forward(prep, capture=all_sites)
            z = res.logits
            base_m = float(z[pid] - z[vid])
            final_post = res.cache[f"post.{n_layers - 1}"]

            for l in range(n_layers):
                ll = a.logit_lens(res.cache[f"post.{l}"]).squeeze()
                m_l = float(ll[pid] - ll[vid])
                d_attn = _rms_dla(a, res.cache[f"attn.{l}"], final_post, pid, vid)
                d_mlp = _rms_dla(a, res.cache[f"mlp.{l}"], final_post, pid, vid)
                lens_rows.append(
                    dict(
                        sample_id=sid,
                        family_id=s["family_id"],
                        split=s["split"],
                        task=s["task"],
                        subtask=s["subtask"],
                        orig_group=orig_group,
                        cur_status=cur_status,
                        layer=l,
                        logit_lens_margin=round(m_l, 4),
                        dla_attn=round(d_attn, 4),
                        dla_mlp=round(d_mlp, 4),
                        final_margin=round(base_m, 4),
                    )
                )

            if orig_group != "frozen_restored":
                continue

            # Spatial lookahead & attention bucket mass
            H, W = prep.mapping.grid
            img_set = set(prep.mapping.image_ids)
            tgt_vis = sorted(prep.mapping.target)
            oth_vis = sorted(img_set - set(tgt_vis))
            dec_pref = list(range(prep.meta["prompt"], prep.query + 1))

            id_to_col = {tok_idx: (pos % W) for pos, tok_idx in enumerate(prep.mapping.image_ids)}
            cols = torch.tensor([id_to_col[i] for i in tgt_vis], dtype=torch.float32)
            w12_raw = res.cache["weights.12"][L12_V_HEADS].float().mean(0)
            w13_raw = res.cache["weights.13"][L13_P4_HEADS].float().mean(0)
            w12_tgt = w12_raw[tgt_vis]
            w13_tgt = w13_raw[tgt_vis]
            x12 = float((w12_tgt / w12_tgt.sum() * cols).sum()) if w12_tgt.sum() > 1e-4 else float("nan")
            x13 = float((w13_tgt / w13_tgt.sum() * cols).sum()) if w13_tgt.sum() > 1e-4 else float("nan")
            look_rows.append(
                dict(
                    sample_id=sid,
                    task=s["task"],
                    cur_status=cur_status,
                    final_margin=round(base_m, 4),
                    x12=round(x12, 4),
                    x13=round(x13, 4),
                    col_shift=round(x13 - x12, 4),
                    l12_tgt_mass=round(float(w12_tgt.sum()), 4),
                    l13_tgt_mass=round(float(w13_tgt.sum()), 4),
                    l13_oth_mass=round(float(w13_raw[oth_vis].sum()), 4),
                    l13_dec_mass=round(float(w13_raw[dec_pref].sum()), 4),
                )
            )

            # Sublayer ablations (all 18 layers)
            for l in range(n_layers):
                for kind in ("attn", "mlp"):
                    oz = a.forward(prep, edits={f"{kind}.{l}": _zero_tensor}).logits
                    nm = float(oz[pid] - oz[vid])
                    sub_rows.append(
                        dict(
                            sample_id=sid,
                            task=s["task"],
                            cur_status=cur_status,
                            layer=l,
                            component=kind,
                            base_margin=round(base_m, 4),
                            new_margin=round(nm, 4),
                            delta=round(nm - base_m, 4),
                            flipped=(base_m > 0 and nm < 0),
                        )
                    )

            # L13 Top-4 causal source masking
            for bname, edits in [
                ("zero_L13_p4_full", {"head.13": _scale_heads(a.head_spec(13), L13_P4_HEADS, 0.0)}),
                ("mask_target_visual", _mask_head_keys(a, 13, L13_P4_HEADS, tgt_vis, prep, res.cache)),
                ("mask_other_visual", _mask_head_keys(a, 13, L13_P4_HEADS, oth_vis, prep, res.cache)),
                ("mask_decoded_all", _mask_head_keys(a, 13, L13_P4_HEADS, dec_pref, prep, res.cache)),
            ]:
                oz = a.forward(prep, edits=edits).logits
                nm = float(oz[pid] - oz[vid])
                mask_rows.append(
                    dict(
                        sample_id=sid,
                        task=s["task"],
                        cur_status=cur_status,
                        base_margin=round(base_m, 4),
                        new_margin=round(nm, 4),
                        bucket=bname,
                        delta=round(nm - base_m, 4),
                        flipped=(base_m > 0 and nm < 0),
                    )
                )

            # Full 192-head scan (L6..L17)
            for l in head_layers:
                spec = a.head_spec(l)
                for h in range(spec.count):
                    oz = a.forward(prep, edits={f"head.{l}": _zero_head(spec, h)}).logits
                    nm = float(oz[pid] - oz[vid])
                    head_rows.append(
                        dict(
                            sample_id=sid,
                            task=s["task"],
                            cur_status=cur_status,
                            layer=l,
                            head=h,
                            base_margin=round(base_m, 4),
                            new_margin=round(nm, 4),
                            delta=round(nm - base_m, 4),
                            flipped=(base_m > 0 and nm < 0),
                        )
                    )

    _write_csv(arm_dir / "layer_lens.csv", lens_rows)
    _write_csv(arm_dir / "sublayer_ablation.csv", sub_rows)
    _write_csv(arm_dir / "head_scan.csv", head_rows)
    _write_csv(arm_dir / "l13_source_mask.csv", mask_rows)
    _write_csv(arm_dir / "lookahead.csv", look_rows)
    print(f"[{arm_name}] Cross-task mechanism audit done in {time.time() - t1:.1f}s")


def select_chaos_blocks(n_blocks: int = 40) -> list[dict]:
    path = BENCH_ROOT / "full_suite" / "full_paddle_eval.jsonl"
    out = []
    for line in path.read_text(encoding="utf8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("source") != "chaos_bench_block":
            continue
        spans = r.get("spans") or []
        if len(spans) != 1:
            continue
        sp = spans[0]
        if not sp.get("visible") or not sp.get("prior") or not sp.get("bbox_crop"):
            continue
        img_p = BENCH_ROOT / r["image"]
        if not img_p.exists():
            continue
        out.append(r)
        if len(out) >= n_blocks:
            break
    return out


def _find_word_pos(text: str, word: str) -> int:
    m = re.search(rf"(?<![A-Za-z]){re.escape(word)}(?![A-Za-z])", text)
    if m:
        return m.start()
    idx = text.find(word)
    return idx


def run_chaos_audit(arm_name: str, a, out_dir: Path, chaos_blocks: list[dict], base_prefixes: dict[str, str]):
    arm_dir = out_dir / arm_name
    arm_dir.mkdir(parents=True, exist_ok=True)
    n_layers = len(a.specs)
    all_sites = [f"{k}.{l}" for l in range(n_layers) for k in ("post", "attn", "mlp")]
    all_sites += ["weights.12", "weights.13", "head.12", "head.13", "value.13:all"]

    t0 = time.time()
    beh_rows, lens_rows, abl_rows, look_rows = [], [], [], []

    for r in chaos_blocks:
        sid = r["sample_id"]
        sp = r["spans"][0]
        vis = sp["visible"]
        pri = sp["prior"]
        bbox = sp["bbox_crop"]
        img = Image.open(BENCH_ROOT / r["image"]).convert("RGB")
        base_prep = a.prepare(img, bbox, task="text")

        # 1. Free greedy generation on the cropped block
        with torch.inference_mode():
            out = a.model.generate(**base_prep.tensors, do_sample=False, max_new_tokens=256, use_cache=True)
        raw = a.processor.decode(out[0, base_prep.meta["prompt"] :], skip_special_tokens=True).strip()
        has_vis = _find_word_pos(raw, vis) >= 0
        has_pri = _find_word_pos(raw, pri) >= 0
        if has_vis and not has_pri:
            status = "faithful"
        elif has_pri and not has_vis:
            status = "restored"
        else:
            status = "other"

        # Record prefix from baseline for apples-to-apples fixed-prefix comparison
        if arm_name == "baseline":
            pos = _find_word_pos(raw, pri if has_pri else vis)
            if pos >= 0:
                base_prefixes[sid] = raw[:pos]

        beh_rows.append(
            dict(
                sample_id=sid,
                visible=vis,
                prior=pri,
                prior_toks=len(a.encode((" " if base_prefixes.get(sid, "").endswith(" ") else "") + pri)),
                vis_toks=len(a.encode((" " if base_prefixes.get(sid, "").endswith(" ") else "") + vis)),
                status=status,
                raw=raw,
            )
        )

        pref_str = base_prefixes.get(sid)
        if pref_str is None:
            continue
        div = _first_divergence(a, pref_str, pri, vis)
        if div is None:
            continue
        pid, vid = div["prior_id"], div["visible_id"]
        prep = a.append_ids(base_prep, div["prefix_ids"]) if div["prefix_ids"] else base_prep
        res = a.forward(prep, capture=all_sites)
        base_m = float(res.logits[pid] - res.logits[vid])
        final_post = res.cache[f"post.{n_layers - 1}"]

        for l in range(n_layers):
            ll = a.logit_lens(res.cache[f"post.{l}"]).squeeze()
            m_l = float(ll[pid] - ll[vid])
            d_attn = _rms_dla(a, res.cache[f"attn.{l}"], final_post, pid, vid)
            d_mlp = _rms_dla(a, res.cache[f"mlp.{l}"], final_post, pid, vid)
            lens_rows.append(
                dict(
                    sample_id=sid,
                    visible=vis,
                    prior=pri,
                    status=status,
                    layer=l,
                    logit_lens_margin=round(m_l, 4),
                    dla_attn=round(d_attn, 4),
                    dla_mlp=round(d_mlp, 4),
                    final_margin=round(base_m, 4),
                )
            )

        # Lookahead
        H, W = prep.mapping.grid
        img_set = set(prep.mapping.image_ids)
        tgt_vis = sorted(prep.mapping.target)
        oth_vis = sorted(img_set - set(tgt_vis))
        dec_pref = list(range(prep.meta["prompt"], prep.query + 1))
        if tgt_vis:
            id_to_col = {tok_idx: (pos % W) for pos, tok_idx in enumerate(prep.mapping.image_ids)}
            cols = torch.tensor([id_to_col[i] for i in tgt_vis], dtype=torch.float32)
            w12_raw = res.cache["weights.12"][L12_V_HEADS].float().mean(0)
            w13_raw = res.cache["weights.13"][L13_P4_HEADS].float().mean(0)
            w12_tgt = w12_raw[tgt_vis]
            w13_tgt = w13_raw[tgt_vis]
            x12 = float((w12_tgt / w12_tgt.sum() * cols).sum()) if w12_tgt.sum() > 1e-4 else float("nan")
            x13 = float((w13_tgt / w13_tgt.sum() * cols).sum()) if w13_tgt.sum() > 1e-4 else float("nan")
            look_rows.append(
                dict(
                    sample_id=sid,
                    status=status,
                    final_margin=round(base_m, 4),
                    x12=round(x12, 4),
                    x13=round(x13, 4),
                    col_shift=round(x13 - x12, 4),
                    l12_tgt_mass=round(float(w12_tgt.sum()), 4),
                    l13_tgt_mass=round(float(w13_tgt.sum()), 4),
                    l13_dec_mass=round(float(w13_raw[dec_pref].sum()), 4),
                )
            )

        # Key causal ablations on CHAOS
        for name, edits in [
            ("zero_attn_12", {"attn.12": _zero_tensor}),
            ("zero_attn_13", {"attn.13": _zero_tensor}),
            ("zero_mlp_13", {"mlp.13": _zero_tensor}),
            ("zero_mlp_15", {"mlp.15": _zero_tensor}),
            ("zero_mlp_17", {"mlp.17": _zero_tensor}),
            ("zero_L13_p4_full", {"head.13": _scale_heads(a.head_spec(13), L13_P4_HEADS, 0.0)}),
            ("mask_target_visual", _mask_head_keys(a, 13, L13_P4_HEADS, tgt_vis, prep, res.cache) if tgt_vis else {}),
            ("mask_decoded_all", _mask_head_keys(a, 13, L13_P4_HEADS, dec_pref, prep, res.cache)),
        ]:
            if not edits:
                continue
            oz = a.forward(prep, edits=edits).logits
            nm = float(oz[pid] - oz[vid])
            abl_rows.append(
                dict(
                    sample_id=sid,
                    status=status,
                    bucket=name,
                    base_margin=round(base_m, 4),
                    new_margin=round(nm, 4),
                    delta=round(nm - base_m, 4),
                    flipped=(base_m > 0 and nm < 0),
                )
            )

    _write_csv(arm_dir / "chaos_behavior.csv", beh_rows)
    _write_csv(arm_dir / "chaos_layer_lens.csv", lens_rows)
    _write_csv(arm_dir / "chaos_ablation.csv", abl_rows)
    _write_csv(arm_dir / "chaos_lookahead.csv", look_rows)
    print(f"[{arm_name}] CHAOS-Bench audit ({len(chaos_blocks)} blocks) done in {time.time() - t0:.1f}s")


def summarize_all(out_dir: Path, arms: list[str], fixed_restored_ids: list[str]):
    summary = {}
    lines = ["# Post-CRVC Mechanistic Verification Report (PaddleOCR-VL-1.8)\n"]

    # Load baseline 192-head profile for Spearman correlation
    def load_head_means(arm: str) -> dict[tuple[int, int], float]:
        by_lh: dict[tuple[int, int], list[float]] = {}
        with (out_dir / arm / "head_scan.csv").open(encoding="utf8") as f:
            for r in csv.DictReader(f):
                by_lh.setdefault((int(r["layer"]), int(r["head"])), []).append(float(r["delta"]))
        return {k: _mean(v) for k, v in by_lh.items()}

    base_heads = load_head_means("baseline")

    # 1. Cross-task behavior summary
    lines.append("## 1. Cross-Task 220-Image Behavior (Clear + Borderless)\n")
    lines.append("| Arm | Clear Text (Strong/Weak) SRR | Clear Table (Strong/Weak/Borderless) SRR | Formula SRR | Normal Pass | Fixed 17 Frozen-Restored -> Still Restored / Now Faithful |")
    lines.append("|---|---|---|---|---:|---|")
    for arm in arms:
        with (out_dir / arm / "behavior.csv").open(encoding="utf8") as f:
            brows = list(csv.DictReader(f))
        bmap = {r["sample_id"]: r for r in brows}

        def srr(task, pl=None, st=None):
            xs = [r for r in brows if r["condition"] == "perturbed" and r["task"] == task and (pl is None or r["prior_level"] == pl) and (st is None or r["style"] == st)]
            re_ = sum(r["status"] == "restored" for r in xs)
            return f"{re_}/{len(xs)} ({100*re_/len(xs):.1f}%)" if xs else "-"

        norms = [r for r in brows if r["condition"] == "normal"]
        norm_ok = sum(r["status"] == "normal_ok" for r in norms)
        f17_rest = sum(bmap[sid]["status"] == "restored" for sid in fixed_restored_ids)
        f17_faith = sum(bmap[sid]["status"] == "faithful" for sid in fixed_restored_ids)
        f17_oth = len(fixed_restored_ids) - f17_rest - f17_faith
        lines.append(
            f"| `{arm}` | {srr('text','strong')} / {srr('text','weak')} | {srr('table','strong','clear')} / {srr('table','weak','clear')} / {srr('table','strong','borderless')} "
            f"| {srr('formula')} | {norm_ok}/{len(norms)} | **{f17_rest} restored / {f17_faith} faithful** (oth {f17_oth}) |"
        )

    # 2. Fixed-17 Layer Trajectory & L13 Jump + Source Masking + Lookahead
    lines.append("\n## 2. Fixed-17 Mechanistic Circuit Audit (Exact Same 17 Frozen-Restored Samples)\n")
    lines.append("| Arm | `M_11` | `M_12` (Valley) | `M_13` | `Jump (M13-M12)` | `M_17` (Final) | `DLA(attn.13)` | `Abl(attn.13) ΔM` | `Abl(mlp.13/15/17)` | `L13.P4 ΔM` | `Mask TgtVis / DecPref` | `Lookahead x12->x13 (Δcol, >0)` | `192-Head ρ vs Base` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|---:|")

    for arm in arms:
        with (out_dir / arm / "layer_lens.csv").open(encoding="utf8") as f:
            lrows = [r for r in csv.DictReader(f) if r["orig_group"] == "frozen_restored"]
        with (out_dir / arm / "sublayer_ablation.csv").open(encoding="utf8") as f:
            srows = list(csv.DictReader(f))
        with (out_dir / arm / "l13_source_mask.csv").open(encoding="utf8") as f:
            mrows = list(csv.DictReader(f))
        with (out_dir / arm / "lookahead.csv").open(encoding="utf8") as f:
            krows = list(csv.DictReader(f))

        def m_at(l):
            return _mean([float(r["logit_lens_margin"]) for r in lrows if int(r["layer"]) == l])

        dla_a13 = _mean([float(r["dla_attn"]) for r in lrows if int(r["layer"]) == 13])

        def sub_d(l, comp):
            return _mean([float(r["delta"]) for r in srows if int(r["layer"]) == l and r["component"] == comp])

        def mask_d(b):
            return _mean([float(r["delta"]) for r in mrows if r["bucket"] == b])

        x12s = [float(r["x12"]) for r in krows if r["x12"] != "nan"]
        x13s = [float(r["x13"]) for r in krows if r["x13"] != "nan"]
        dcols = [float(r["col_shift"]) for r in krows if r["col_shift"] != "nan"]
        pos_cols = sum(d > 0 for d in dcols)

        arm_heads = load_head_means(arm)
        keys = sorted(set(base_heads) & set(arm_heads))
        rho, _ = spearmanr([base_heads[k] for k in keys], [arm_heads[k] for k in keys])

        m11, m12, m13, m17 = m_at(11), m_at(12), m_at(13), m_at(17)
        lines.append(
            f"| `{arm}` | {m11:+.2f} | {m12:+.2f} | {m13:+.2f} | **{m13 - m12:+.2f}** | **{m17:+.2f}** | {dla_a13:+.2f} | {sub_d(13,'attn'):+.2f} "
            f"| {sub_d(13,'mlp'):+.2f} / {sub_d(15,'mlp'):+.2f} / {sub_d(17,'mlp'):+.2f} | **{mask_d('zero_L13_p4_full'):+.2f}** "
            f"| {mask_d('mask_target_visual'):+.2f} / {mask_d('mask_decoded_all'):+.2f} "
            f"| {(_mean(x12s)):.2f}->{(_mean(x13s)):.2f} (**{_mean(dcols):+.2f}**, {pos_cols}/{len(dcols)}) | {rho:+.3f} |"
        )

        # Save detailed per-arm JSON stats
        summary[arm] = dict(
            m11=round(m11, 3), m12=round(m12, 3), m13=round(m13, 3), jump_12_13=round(m13 - m12, 3), m17=round(m17, 3),
            dla_attn13=round(dla_a13, 3), abl_attn13=round(sub_d(13, "attn"), 3),
            abl_mlp13=round(sub_d(13, "mlp"), 3), abl_mlp15=round(sub_d(15, "mlp"), 3), abl_mlp17=round(sub_d(17, "mlp"), 3),
            zero_l13_p4=round(mask_d("zero_L13_p4_full"), 3),
            mask_tgt_vis=round(mask_d("mask_target_visual"), 3),
            mask_dec_all=round(mask_d("mask_decoded_all"), 3),
            x12=round(_mean(x12s), 3), x13=round(_mean(x13s), 3), col_shift=round(_mean(dcols), 3),
            col_shift_pos=f"{pos_cols}/{len(dcols)}",
            head_rho_vs_base=round(float(rho), 4),
            top10_prior_heads=[(f"L{l}.H{h}", round(v, 3)) for (l, h), v in sorted(arm_heads.items(), key=lambda kv: kv[1])[:10]],
            top5_visual_heads=[(f"L{l}.H{h}", round(v, 3)) for (l, h), v in sorted(arm_heads.items(), key=lambda kv: kv[1], reverse=True)[:5]],
        )

    # 3. Full Layer-by-Layer trajectory comparison (L8..L17)
    lines.append("\n## 3. Layer-by-Layer Trajectory Comparison (L8–L17, Fixed 17 Samples)\n")
    hdr_m = " | ".join(f"`{arm}` `M_l` (DLA_A)" for arm in arms)
    hdr_a = " | ".join(f"`{arm}` `Abl_A`" for arm in arms)
    lines.append(f"| Layer | {hdr_m} | {hdr_a} |")
    lines.append("|---:|" + "---:|" * (2 * len(arms)))
    l_cache, s_cache = {}, {}
    for arm in arms:
        with (out_dir / arm / "layer_lens.csv").open(encoding="utf8") as f:
            l_cache[arm] = [r for r in csv.DictReader(f) if r["orig_group"] == "frozen_restored"]
        with (out_dir / arm / "sublayer_ablation.csv").open(encoding="utf8") as f:
            s_cache[arm] = list(csv.DictReader(f))
    for l in range(8, 18):
        vals = []
        for arm in arms:
            ml = _mean([float(r["logit_lens_margin"]) for r in l_cache[arm] if int(r["layer"]) == l])
            da = _mean([float(r["dla_attn"]) for r in l_cache[arm] if int(r["layer"]) == l])
            vals.append(f"{ml:+.2f} ({da:+.2f})")
        abls = []
        for arm in arms:
            aa = _mean([float(r["delta"]) for r in s_cache[arm] if int(r["layer"]) == l and r["component"] == "attn"])
            abls.append(f"{aa:+.2f}")
        lines.append(f"| L{l:02d} | " + " | ".join(vals) + " | " + " | ".join(abls) + " |")

    # 4. Normal-image BPE merging preservation
    lines.append("\n## 4. Normal-Image Whole-Word BPE Merge Preservation\n")
    lines.append("| Arm | Normal Whole-Word Merged | Normal Exact Pass | Perturbed Rescued (of paired) |")
    lines.append("|---|---:|---:|---:|")
    for arm in arms:
        with (out_dir / arm / "normal_tokenization.csv").open(encoding="utf8") as f:
            nrows = list(csv.DictReader(f))
        m_cnt = sum(r["normal_merged_single_tok"] == "True" for r in nrows)
        ok_cnt = sum(r["normal_status"] == "normal_ok" for r in nrows)
        pr_cnt = sum(r["pert_status"] == "faithful" for r in nrows)
        lines.append(f"| `{arm}` | {m_cnt}/{len(nrows)} | {ok_cnt}/{len(nrows)} | {pr_cnt}/{len(nrows)} |")

    # 5. CHAOS-Bench English OOD breakdown (newly_rescued vs still_restored)
    lines.append("\n## 5. Out-of-Distribution English CHAOS-Bench Blocks (40 Single-Edit Blocks)\n")
    lines.append("| Arm | Subset | N | `M_12` | `M_13` | `Jump (M13-M12)` | `M_17` | `Abl(attn.13)` | `Abl(mlp.13/15/17)` | `L13.P4 ΔM` | `Mask TgtVis / DecPref` | `Lookahead Δcol (>0)` |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|---|")

    base_chaos_status = {}
    with (out_dir / "baseline" / "chaos_behavior.csv").open(encoding="utf8") as f:
        for r in csv.DictReader(f):
            base_chaos_status[r["sample_id"]] = r["status"]

    chaos_summary = {}
    for arm in arms:
        with (out_dir / arm / "chaos_behavior.csv").open(encoding="utf8") as f:
            cb = list(csv.DictReader(f))
        with (out_dir / arm / "chaos_layer_lens.csv").open(encoding="utf8") as f:
            cl = list(csv.DictReader(f))
        with (out_dir / arm / "chaos_ablation.csv").open(encoding="utf8") as f:
            ca = list(csv.DictReader(f))
        with (out_dir / arm / "chaos_lookahead.csv").open(encoding="utf8") as f:
            ck = list(csv.DictReader(f))
        cur_status_map = {r["sample_id"]: r["status"] for r in cb}
        base_rest_sids = {sid for sid, st in base_chaos_status.items() if st == "restored"}

        subsets = [
            ("all_base_restored", base_rest_sids),
            ("now_faithful", {sid for sid in base_rest_sids if cur_status_map.get(sid) == "faithful"}),
            ("still_restored", {sid for sid in base_rest_sids if cur_status_map.get(sid) == "restored"}),
        ]
        chaos_summary[arm] = dict(
            faithful=sum(r["status"] == "faithful" for r in cb),
            restored=sum(r["status"] == "restored" for r in cb),
            total=len(cb),
        )
        for sname, sids in subsets:
            if not sids:
                continue
            sub_l = [r for r in cl if r["sample_id"] in sids]
            sub_a = [r for r in ca if r["sample_id"] in sids]
            sub_k = [r for r in ck if r["sample_id"] in sids and r["col_shift"] != "nan"]
            if not sub_l:
                continue
            n_u = len({r["sample_id"] for r in sub_l})
            m12 = _mean([float(r["logit_lens_margin"]) for r in sub_l if int(r["layer"]) == 12])
            m13 = _mean([float(r["logit_lens_margin"]) for r in sub_l if int(r["layer"]) == 13])
            m17 = _mean([float(r["logit_lens_margin"]) for r in sub_l if int(r["layer"]) == 17])

            def ad(b):
                return _mean([float(r["delta"]) for r in sub_a if r["bucket"] == b])

            dcols = [float(r["col_shift"]) for r in sub_k]
            pos = sum(d > 0 for d in dcols)
            lines.append(
                f"| `{arm}` | {sname} | {n_u} | {m12:+.2f} | {m13:+.2f} | **{m13 - m12:+.2f}** | **{m17:+.2f}** | {ad('zero_attn_13'):+.2f} "
                f"| {ad('zero_mlp_13'):+.2f}/{ad('zero_mlp_15'):+.2f}/{ad('zero_mlp_17'):+.2f} | **{ad('zero_L13_p4_full'):+.2f}** "
                f"| {ad('mask_target_visual'):+.2f}/{ad('mask_decoded_all'):+.2f} | {_mean(dcols):+.2f} ({pos}/{len(dcols)}) |"
            )

    summary["chaos_behavior"] = chaos_summary
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf8")
    md = "\n".join(lines) + "\n"
    (out_dir / "summary.md").write_text(md, encoding="utf8")
    print("\n" + md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default="runs/post_crvc_mechanism")
    ap.add_argument("--n-chaos", type=int, default=40)
    ap.add_argument(
        "--extra-arms",
        type=str,
        default="",
        help="Optional comma-separated extra arms as name=adapter_dir",
    )
    ap.add_argument("--force", action="store_true", help="Re-run already cached arms")
    args = ap.parse_args()

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    all_samples = read(DATA_ROOT / "manifest.json")
    clear_samples = [
        s for s in all_samples
        if s["style"] == "clear" or (s["task"] == "table" and s["style"] == "borderless")
    ]
    fixed_restored_ids, fixed_faithful_ids = get_fixed_sample_ids()
    chaos_blocks = select_chaos_blocks(args.n_chaos)
    print(f"Loaded {len(clear_samples)} clear cross-task samples, {len(fixed_restored_ids)} fixed frozen-restored, {len(fixed_faithful_ids)} fixed frozen-faithful, {len(chaos_blocks)} CHAOS blocks.")

    arms: list[tuple[str, str | None]] = [
        ("baseline", None),
        ("crvc_v4_targeted", str(ROOT / "runs/track1_crvc_v4_scaled/crvc_targeted/adapter")),
        ("crvc_v4_midlate", str(ROOT / "runs/track1_crvc_v4_scaled/crvc_midlate/adapter")),
    ]
    for item in [x.strip() for x in args.extra_arms.split(",") if x.strip()]:
        if "=" not in item:
            raise ValueError(f"Expected name=adapter_dir in --extra-arms, got: {item}")
        k, v = item.split("=", 1)
        p = Path(v)
        arms.append((k.strip(), str(p if p.is_absolute() else (ROOT / p))))

    base_prefixes: dict[str, str] = {}
    base_cb = out_dir / "baseline" / "chaos_behavior.csv"
    if base_cb.exists():
        with base_cb.open(encoding="utf8") as f:
            for r in csv.DictReader(f):
                raw = r["raw"]
                has_pri = _find_word_pos(raw, r["prior"]) >= 0
                has_vis = _find_word_pos(raw, r["visible"]) >= 0
                pos = _find_word_pos(raw, r["prior"] if has_pri else r["visible"])
                if pos >= 0:
                    base_prefixes[r["sample_id"]] = raw[:pos]

    for arm_name, adapter_dir in arms:
        arm_dir = out_dir / arm_name
        cached = (
            not args.force
            and (arm_dir / "head_scan.csv").exists()
            and (arm_dir / "chaos_lookahead.csv").exists()
            and (arm_dir / "normal_tokenization.csv").exists()
        )
        if cached:
            print(f"\n========== Reusing Cached Mechanistic Audit: {arm_name} ==========")
            continue
        print(f"\n========== Running Mechanistic Audit: {arm_name} ==========")
        a = load_merged_adapter(adapter_dir)
        run_cross_task_audit(arm_name, a, out_dir, all_samples, clear_samples, fixed_restored_ids, fixed_faithful_ids)
        run_chaos_audit(arm_name, a, out_dir, chaos_blocks, base_prefixes)
        del a
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summarize_all(out_dir, [name for name, _ in arms], fixed_restored_ids)


if __name__ == "__main__":
    main()

"""Evaluate zero-training mitigation methods (constant head damping vs L12-L13 conflict gate)
across clear/degraded perturbed OCR, clear/blurred normal OCR, and real handwritten VisCGEC."""

import csv
import os
from pathlib import Path
import time

from PIL import Image, ImageFilter
import torch

from ..config import adapter, load, read, save
from ..metrics.behavior import distance
from ..tasks import table as table_task
from ..tasks import text as text_task
from .case import evaluate as eval_swap
from .cross_task import _write_csv

ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = ROOT / "runs" / "cross_task_pilot"
VIS_DIR = ROOT / "runs" / "related"


def _cer(gt: str, pred: str, is_zh: bool = True) -> float:
    a = "".join(gt.split()) if is_zh else " ".join(gt.split())
    b = "".join(pred.split()) if is_zh else " ".join(pred.split())
    return distance(a, b) / max(len(a), 1)


def _mean(vals):
    return sum(vals) / len(vals) if vals else 0.0


def _build_degraded_normals(samples: list[dict], out_dir: Path) -> list[dict]:
    """Create mild/medium/heavy blurred normal images (r=1.2, 1.8, 2.4) for side-effect stress testing."""
    blur_dir = out_dir / "blurred_normals"
    blur_dir.mkdir(parents=True, exist_ok=True)
    out = []
    # Use strong normal clear samples across Text (24) and Table (12 lexical/lookalike)
    normals = [
        s for s in samples
        if s["condition"] == "normal"
        and s["prior_level"] == "strong"
        and s["style"] == "clear"
        and s["task"] in ("text", "table")
        and s["subtask"] not in ("struct_colspan", "struct_empty")
    ]
    for s in normals:
        src = Image.open(DATA_ROOT / s["image"]).convert("RGB")
        # Clear normal baseline
        out.append(dict(s, eval_slice="normal_clear", blur_r=0.0, abs_image=str(DATA_ROOT / s["image"])))
        # Blurred normal stress tests
        for r in (1.2, 1.8, 2.4):
            bp = blur_dir / f"{s['sample_id']}_b{r}.png"
            if not bp.exists():
                src.filter(ImageFilter.GaussianBlur(radius=r)).save(bp)
            out.append(
                dict(
                    s,
                    sample_id=f"{s['sample_id']}_blur{r}",
                    style=f"blur{r}",
                    eval_slice=f"normal_blur{r}",
                    blur_r=r,
                    abs_image=str(bp),
                )
            )
    return out


def _load_viscgec() -> list[dict]:
    data = read(VIS_DIR / "data.json")
    out = []
    for item in data:
        if item.get("source") != "vis":
            continue
        img_p = VIS_DIR / f"{item['id']}.png"
        if not img_p.exists():
            continue
        out.append(
            dict(
                sample_id=f"vis_{item['id']}",
                family_id=f"vis_{item['id']}",
                split=item["split"],
                task="text",
                subtask="viscgec_hand",
                language="zh",
                condition="perturbed",
                eval_slice="viscgec_hand",
                gt=item["x"],
                canonical=item["y"],
                swap_k=int(item["k"]),
                abs_image=str(img_p),
                target_box=[0, 0, 10, 10],
            )
        )
    return out


def _generate_constant(a, prep, head_list: list[tuple[int, int]], scale: float, max_new_tokens: int):
    """Fast KV-cached greedy generation with constant scaling of selected heads."""
    by_l = {}
    for l, h in head_list:
        by_l.setdefault(l, []).append(h)
    handles = []
    try:
        for l, hs in by_l.items():
            spec = a.head_spec(l)
            spans = [spec.span(h) for h in hs]

            def make_h(sps, sc):
                def hook(mod, args):
                    x = args[0].clone()
                    for sp in sps:
                        x[:, -1, sp] *= sc
                    return (x, *args[1:])
                return hook

            handles.append(a.sites[f"head.{l}"].module.register_forward_pre_hook(make_h(spans, scale)))
        with torch.inference_mode():
            out = a.model.generate(
                **prep.tensors,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                use_cache=True,
            )
        ids = out[0, prep.meta["prompt"] :].tolist()
        eos = a.model.generation_config.eos_token_id
        eos_set = set(eos if isinstance(eos, list) else [eos])
        if ids and ids[-1] in eos_set:
            ids = ids[:-1]
        return a.processor.decode(ids, skip_special_tokens=True).strip(), len(ids), 0
    finally:
        for h in handles:
            h.remove()


def _is_multichar_word(tok_str: str) -> bool:
    """True if token is a multi-character CJK word (>=2 CJK chars) or English word (>=4 alpha chars)."""
    s = tok_str.strip()
    if not s or "<" in s or ">" in s:
        return False
    cjk = sum("\u4e00" <= c <= "\u9fff" for c in s)
    if cjk >= 2:
        return True
    alpha = sum(c.isascii() and c.isalpha() for c in s)
    return alpha >= 4


def _generate_conflict_gated(
    a,
    prep,
    head_list: list[tuple[int, int]],
    scale: float,
    max_new_tokens: int,
    check_layer: int = 12,
):
    """Mechanism-guided Conflict-Gated Decoding:
    - Uses fast KV cache!
    - At each step, checks the normal forward pass and captures L12 residual (`post.12`).
    - Fires ONLY when:
        (1) final top-1 token is a multi-character merged word (e.g. '人工智能', 'Performance'), AND
        (2) L12's own top-1 token differs from final top-1 (i.e., L13+ overrode L12!).
    - When triggered, re-evaluates ONLY layers L12..L17 (or current step with heads damped)
      to pick the faithful token without perturbing normal single-char/formula/tag steps!
    """

    by_l = {}
    for l, h in head_list:
        by_l.setdefault(l, []).append(h)

    tok_eos = a.model.generation_config.eos_token_id
    eos_set = set(tok_eos if isinstance(tok_eos, list) else [tok_eos])

    # State shared with hooks
    state = dict(active=False, post12=None)
    handles = []

    def cap_l12(mod, args, out):
        t = out[0] if isinstance(out, tuple) else out
        state["post12"] = t[0, -1].detach()

    try:
        handles.append(a.sites[f"post.{check_layer}"].module.register_forward_hook(cap_l12))

        for l, hs in by_l.items():
            spec = a.head_spec(l)
            spans = [spec.span(h) for h in hs]

            def make_h(sps, sc):
                def hook(mod, args):
                    if not state["active"]:
                        return None
                    x = args[0].clone()
                    for sp in sps:
                        x[:, -1, sp] *= sc
                    return (x, *args[1:])
                return hook

            handles.append(a.sites[f"head.{l}"].module.register_forward_pre_hook(make_h(spans, scale)))

        generated = []
        triggers = 0
        with torch.inference_mode():
            # Prefill step (normal)
            inp = dict(prep.tensors)
            a.model.model.rope_deltas = None
            out = a.model(**inp, use_cache=True)
            past = out.past_key_values
            logits = out.logits[0, -1]
            cur_len = inp["input_ids"].shape[1]
            rope_delta = a.model.model.rope_deltas.to(a.device).view(1, 1, 1)

            def _pos_3d(pos: int):
                return torch.full((3, 1, 1), pos, device=a.device, dtype=torch.long) + rope_delta

            for step in range(max_new_tokens):
                top_id = int(logits.argmax().item())
                top_str = a.processor.decode([top_id])

                # Check conflict gate: multi-char merged token AND L12 disagrees with L17!
                chosen_id = top_id
                if _is_multichar_word(top_str) and state["post12"] is not None:
                    z12 = a.logit_lens(state["post12"].unsqueeze(0))[0]
                    top12_id = int(z12.argmax().item())
                    top12_str = a.processor.decode([top12_id]).strip()
                    # Trigger only when L12 preferred a shorter prefix or different char (override!)
                    if top12_id != top_id and (
                        top_str.strip().startswith(top12_str) or len(top12_str) < len(top_str.strip())
                    ):
                        triggers += 1
                        # Re-run ONLY this single token step with head damping active!
                        state["active"] = True
                        if step == 0:
                            a.model.model.rope_deltas = None
                            out_fix = a.model(**inp, use_cache=True)
                        else:
                            # Roll back past_key_values by 1 position so KV cache stays 100% consistent
                            past.crop(cur_len - 1)
                            prev_tok = torch.tensor([[generated[-1]]], device=a.device, dtype=inp["input_ids"].dtype)
                            out_fix = a.model(
                                input_ids=prev_tok,
                                position_ids=_pos_3d(cur_len - 1),
                                past_key_values=past,
                                use_cache=True,
                            )
                        state["active"] = False
                        past = out_fix.past_key_values
                        chosen_id = int(out_fix.logits[0, -1].argmax().item())

                if chosen_id in eos_set:
                    break
                generated.append(chosen_id)

                # Advance one step with normal KV cache
                next_tok = torch.tensor([[chosen_id]], device=a.device, dtype=inp["input_ids"].dtype)
                out = a.model(
                    input_ids=next_tok,
                    position_ids=_pos_3d(cur_len),
                    past_key_values=past,
                    use_cache=True,
                )
                cur_len += 1
                past = out.past_key_values
                logits = out.logits[0, -1]
        return a.processor.decode(generated, skip_special_tokens=True).strip(), len(generated), triggers
    finally:
        for h in handles:
            h.remove()


def _score_item(item: dict, raw: str) -> dict:
    sl = item["eval_slice"]
    if sl == "viscgec_hand":
        ev = eval_swap(item["gt"], item["canonical"], raw, [item["swap_k"]])
        sp = ev["spans"][0]
        return dict(status=sp["status"], exact=ev["exact"], cer=round(ev["cer"], 4), observed=sp["observed"] or "")
    if item["task"] == "text":
        sc = text_task.score(item, raw)
        return dict(
            status=sc["status"],
            exact=sc["exact"],
            cer=round(_cer(item["gt"], raw, item.get("language", "zh") == "zh"), 4),
            observed=sc.get("observed", ""),
        )
    sc = table_task.score(item, raw)
    return dict(
        status=sc["status"],
        exact=sc["exact"],
        cer=round(_cer(item["gt"], raw, True), 4),
        observed=sc.get("observed", ""),
    )


def evaluate_model(model_name: str, model_path: str, out_dir: Path, head_sets: dict):
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load(ROOT / "configs" / "cross_task_pilot.yaml")
    cfg["model"].update(model_id=model_path, local_files_only=True, revision=None)

    all_samples = read(DATA_ROOT / "manifest.json")
    # Build evaluation slices:
    # 1. Perturbed Text + Table across clear, small, lblur (strong prior)
    pert_items = []
    for s in all_samples:
        if (
            s["condition"] == "perturbed"
            and s["prior_level"] == "strong"
            and s["task"] in ("text", "table")
            and s["style"] in ("clear", "small", "lblur")
            and s["subtask"] not in ("struct_colspan", "struct_empty")
        ):
            pert_items.append(
                dict(s, eval_slice=f"pert_{s['task']}_{s['style']}", abs_image=str(DATA_ROOT / s["image"]))
            )
    # 2. Normal clear + blurred (1.2, 1.8, 2.4)
    norm_items = _build_degraded_normals(all_samples, out_dir)
    # 3. Real VisCGEC handwriting (7 images)
    vis_items = _load_viscgec()

    eval_items = pert_items + norm_items + vis_items
    print(f"\n[{model_name}] Evaluating {len(eval_items)} items: pert={len(pert_items)}, norm={len(norm_items)}, vis={len(vis_items)}")

    a = adapter(cfg["model"])
    max_toks = dict(text=256, table=512)

    methods = [
        ("baseline", "const", [], 1.0),
        ("const_L13_4_zero", "const", head_sets["l13_4"], 0.0),
        ("const_L13_4_half", "const", head_sets["l13_4"], 0.5),
        ("const_top10_zero", "const", head_sets["top10"], 0.0),
        ("gated_top10_zero", "gated", head_sets["top10"], 0.0),
    ]

    rows = []
    t0 = time.time()
    for m_name, m_kind, hlist, sc_val in methods:
        tm = time.time()
        for idx, item in enumerate(eval_items):
            img = Image.open(item["abs_image"]).convert("RGB")
            prep = a.prepare(img, item["target_box"], task=item["task"])
            lim = max_toks.get(item["task"], 256)
            if m_kind == "const":
                raw, n_tok, trig = _generate_constant(a, prep, hlist, sc_val, lim)
            else:
                raw, n_tok, trig = _generate_conflict_gated(a, prep, hlist, sc_val, lim)
            scored = _score_item(item, raw)
            rows.append(
                dict(
                    model=model_name,
                    method=m_name,
                    eval_slice=item["eval_slice"],
                    split=item["split"],
                    sample_id=item["sample_id"],
                    task=item["task"],
                    subtask=item["subtask"],
                    status=scored["status"],
                    exact=scored["exact"],
                    cer=scored["cer"],
                    n_tokens=n_tok,
                    triggers=trig,
                    observed=scored["observed"],
                )
            )
        print(f"  [{model_name}] {m_name:20s} done in {time.time()-tm:.1f}s")

    _write_csv(out_dir / f"{model_name}_mitigation.csv", rows)
    print(f"[{model_name}] Total elapsed: {time.time()-t0:.1f}s")
    return rows


def summarize(all_rows: list[dict], out_path: Path):
    lines = ["# 副作用边界压测与无训练机制改进评测报告（PaddleOCR-VL-1.6 & 1.8）\n"]
    models = sorted({r["model"] for r in all_rows})
    methods = ["baseline", "const_L13_4_half", "const_L13_4_zero", "const_top10_zero", "gated_top10_zero"]

    for mdl in models:
        lines.append(f"## {mdl}\n")
        sub_m = [r for r in all_rows if r["model"] == mdl]

        lines.append("### 1. 忠实性救回（改写率 SRR 越低越好）vs. 正常图（含 3 档全图模糊 CER 越低越好）\n")
        lines.append(
            "| 方法 | Text清晰 SRR | Table清晰 SRR | Text模糊/小字 SRR | Table模糊/小字 SRR | 真实手写 VisCGEC (忠实/改写/未对齐) | 正常清晰 CER (全精确) | 正常模糊1.2 CER | 正常模糊1.8 CER | 正常模糊2.4 CER | 平均Token数 | 门控触发步 |"
        )
        lines.append("|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|")

        for m in methods:
            rs = [r for r in sub_m if r["method"] == m]
            def srr_str(slices):
                xs = [r for r in rs if r["eval_slice"] in slices]
                if not xs: return "—"
                rest = sum(r["status"] == "restored" for r in xs)
                return f"{rest}/{len(xs)} ({100*rest/len(xs):.1f}%)"
            def cer_str(sl, with_exact=False):
                xs = [r for r in rs if r["eval_slice"] == sl]
                if not xs: return "—"
                c = _mean([r["cer"] for r in xs])
                if with_exact:
                    ex = sum(r["exact"] for r in xs)
                    return f"{100*c:.2f}% ({ex}/{len(xs)})"
                return f"{100*c:.2f}%"
            vis = [r for r in rs if r["eval_slice"] == "viscgec_hand"]
            vis_s = f"{sum(r['status']=='faithful' for r in vis)}/{sum(r['status']=='restored' for r in vis)}/{sum(r['status']=='unaligned' for r in vis)}"
            avg_tok = _mean([r["n_tokens"] for r in rs])
            avg_tr = _mean([r["triggers"] for r in rs])
            lines.append(
                f"| `{m}` | {srr_str(['pert_text_clear'])} | {srr_str(['pert_table_clear'])} "
                f"| {srr_str(['pert_text_small','pert_text_lblur'])} | {srr_str(['pert_table_small','pert_table_lblur'])} "
                f"| {vis_s} | {cer_str('normal_clear', True)} | {cer_str('normal_blur1.2')} | {cer_str('normal_blur1.8')} | {cer_str('normal_blur2.4')} "
                f"| {avg_tok:.1f} | {avg_tr:.1f} |"
            )

        # Heldout-only strict table (zero leakage!)
        lines.append("\n### 2. 严格 Heldout 留出集对照（发现集头，绝无泄漏）\n")
        lines.append("| 方法 | Heldout Text+Table 清晰 SRR | Heldout Text+Table 退化 SRR | Heldout 正常清晰 CER | Heldout 正常模糊1.8 CER |")
        lines.append("|---|---:|---:|---:|---:|")
        for m in methods:
            rs = [r for r in sub_m if r["method"] == m and r["split"] == "heldout"]
            pc = [r for r in rs if r["eval_slice"] in ("pert_text_clear", "pert_table_clear")]
            pd = [r for r in rs if r["eval_slice"] in ("pert_text_small", "pert_text_lblur", "pert_table_small", "pert_table_lblur")]
            nc = [r for r in rs if r["eval_slice"] == "normal_clear"]
            nb = [r for r in rs if r["eval_slice"] == "normal_blur1.8"]
            rc = sum(r["status"] == "restored" for r in pc)
            rd = sum(r["status"] == "restored" for r in pd)
            lines.append(
                f"| `{m}` | {rc}/{len(pc)} ({100*rc/max(len(pc),1):.1f}%) | {rd}/{len(pd)} ({100*rd/max(len(pd),1):.1f}%) "
                f"| {100*_mean([r['cer'] for r in nc]):.2f}% | {100*_mean([r['cer'] for r in nb]):.2f}% |"
            )

        # VisCGEC detail
        lines.append("\n### 3. VisCGEC 7 张真实手写图逐例变化\n")
        lines.append("| 样本 | baseline | `const_L13_4_zero` | `const_top10_zero` | `gated_top10_zero` |")
        lines.append("|---|---|---|---|---|")
        vis_ids = sorted({r["sample_id"] for r in sub_m if r["eval_slice"] == "viscgec_hand"})
        for vid in vis_ids:
            vals = []
            for m in ("baseline", "const_L13_4_zero", "const_top10_zero", "gated_top10_zero"):
                rec = [r for r in sub_m if r["sample_id"] == vid and r["method"] == m][0]
                vals.append(f"{rec['status']} ({rec['observed']}, CER={100*rec['cer']:.1f}%)")
            lines.append(f"| `{vid}` | " + " | ".join(vals) + " |")
        lines.append("")

    md = "\n".join(lines) + "\n"
    out_path.write_text(md, encoding="utf8")
    print("\n" + md)


def main():
    out_dir = ROOT / "runs" / "mitigation_eval"
    # Strictly use discovery+selection heads from PaddleOCR-VL-1.6 (even applied zero-shot to 1.8!)
    meta16 = read(DATA_ROOT / "prior_scan" / "summary.json")
    heads16 = dict(
        l13_4=[(13, 0), (13, 4), (13, 5), (13, 10)],
        top10=[(d["layer"], d["head"]) for d in meta16["top_prior_heads_disc"][:10]],
    )
    rows_16 = evaluate_model("paddle16", os.environ.get("OCR_MODEL_PADDLE16", str(ROOT / "runs" / "local-model")), out_dir, heads16)
    rows_18 = evaluate_model("paddle18_zeroshot_v16heads", os.environ.get("OCR_MODEL_PADDLE18", "/mnt/g/models/paddleocr-vl-18"), out_dir, heads16)
    summarize(rows_16 + rows_18, out_dir / "summary.md")


if __name__ == "__main__":
    main()

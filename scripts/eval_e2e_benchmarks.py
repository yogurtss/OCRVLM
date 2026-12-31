#!/usr/bin/env python3
"""Official End-to-End OCR-VLM Benchmark Evaluator (Layout + VLM + Official Metrics, No CDM).

Evaluates frozen baselines and merged LoRA adapters (e.g., hard_targeted, crvc_targeted)
end-to-end on strictly held-out subsets of:
  1. OmniDocBench (clear full pages)       -> Official opendatalab/OmniDocBench `end2end_eval` (no CDM)
  2. Real5-OmniDocBench (screen-photo)     -> Official opendatalab/OmniDocBench `end2end_eval` (no CDM)
  3. CHAOS-Bench (full pages via layout)   -> Full-page end-to-end target recall
  4. VisCGEC (`server_vis`, line-level)    -> Official VisCGEC Corpus CER / Char Acc / F1 + Faithful Recall

Model-matched official layout pipelines:
  - PaddleOCR-VL-1.6 -> PP-DocLayoutV3 (polygon/bbox + reading order)
  - PaddleOCR-VL-1.8 -> PP-DocLayoutV4 (quadrilateral perspective crop + D2RO reading order)
  - OvisOCR3 / OXR-1.0 -> Direct full-page (`none`) or configurable layout

Layout predictions are cached per `(suite, layout_model)` so multiple VLM adapters are
compared under 100% identical layout boxes and reading order.
"""

from __future__ import annotations

from argparse import ArgumentParser
import gc
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))


# Official PaddleOCR-VL markdown ignore & non-text media labels (from paddlex 3.8.0)
MARKDOWN_IGNORE_LABELS = {
    "number",
    "footnote",
    "header",
    "header_image",
    "footer",
    "footer_image",
    "aside_text",
    "formula_number",
    "image",
    "chart",
    "seal",
}
TITLE_H1_LABELS = {"doc_title"}
TITLE_H2_LABELS = {"paragraph_title"}
FORMULA_LABELS = {"display_formula", "inline_formula", "formula"}
TABLE_LABELS = {"table"}


# ---------------------------------------------------------------------------
# 1. Isolated Layout Worker (invoked under runs/eval_tools/layout_venv)
# ---------------------------------------------------------------------------

def run_layout_worker(layout_name: str, layout_dir: str, manifest_json: str, out_json: str, device: str) -> None:
    """Run PP-DocLayoutV3 or PP-DocLayoutV4 via PaddleX and save JSON layout boxes."""
    import paddlex as px

    jobs = json.loads(Path(manifest_json).read_text(encoding="utf-8"))
    out_path = Path(out_json)
    cached: dict[str, dict] = {}
    if out_path.exists():
        cached = json.loads(out_path.read_text(encoding="utf-8"))

    pending = [j for j in jobs if j["page_key"] not in cached]
    if not pending:
        print(f"[layout:{layout_name}] All {len(jobs)} pages already cached -> {out_path}", flush=True)
        return

    print(f"[layout:{layout_name}] Loading {layout_dir} on {device} ({len(pending)} pending / {len(jobs)} total)...", flush=True)
    model = px.create_model(model_name=layout_name, model_dir=layout_dir, device=device)
    t0 = time.time()
    for idx, job in enumerate(pending, 1):
        res = list(model.predict(job["image_path"]))[0]
        boxes = []
        for b in res.get("boxes", []):
            entry = {
                "label": str(b.get("label", "")),
                "score": float(b.get("score", 0.0)),
                "coordinate": [float(x) for x in b.get("coordinate", [0, 0, 0, 0])],
                "order": int(b["order"]) if b.get("order") is not None else None,
            }
            if "quad" in b and b["quad"] is not None:
                entry["quad"] = [[float(pt[0]), float(pt[1])] for pt in b["quad"]]
            boxes.append(entry)
        cached[job["page_key"]] = {
            "image_path": job["image_path"],
            "layout_model": layout_name,
            "boxes": boxes,
        }
        if idx % 10 == 0 or idx == len(pending):
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(cached, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"  [layout:{layout_name}] {idx}/{len(pending)} ({time.time()-t0:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# 2. Layout Resolution, Perspective Cropping & Markdown Assembly
# ---------------------------------------------------------------------------

def resolve_layout_spec(layout_arg: str, model_path: str, arch: str, model_root: Path) -> tuple[str | None, str | None]:
    """Match official layout model to VLM version (1.6 -> V3, 1.8 -> V4)."""
    low_arg = layout_arg.lower().strip()
    if low_arg == "none":
        return None, None
    if low_arg == "v3":
        return "PP-DocLayoutV3", str(model_root / "PP-DocLayoutV3")
    if low_arg == "v4":
        return "PP-DocLayoutV4", str(model_root / "PP-DocLayoutV4")
    if low_arg == "auto":
        if arch != "paddle":
            return None, None
        mp = model_path.lower()
        if "16" in mp or "1.6" in mp or "15" in mp or "1.5" in mp:
            return "PP-DocLayoutV3", str(model_root / "PP-DocLayoutV3")
        return "PP-DocLayoutV4", str(model_root / "PP-DocLayoutV4")
    raise ValueError(f"Unknown --layout-model {layout_arg}; use auto|v3|v4|none")


def sort_layout_boxes(boxes: list[dict], keep_ignored: bool = False) -> list[dict]:
    """Order detected layout boxes by predicted reading order (D2RO/V3), filtering ignored labels."""
    filtered = []
    for i, b in enumerate(boxes):
        lbl = b.get("label", "")
        if not keep_ignored and lbl in MARKDOWN_IGNORE_LABELS:
            continue
        x1, y1, x2, y2 = b["coordinate"]
        if (x2 - x1) < 4 or (y2 - y1) < 4:
            continue
        filtered.append((i, b))

    # Boxes with predicted reading `order` come first in exact order; any unnumbered boxes follow by (y1, x1).
    def sort_key(item):
        idx, b = item
        order = b.get("order")
        x1, y1, _, _ = b["coordinate"]
        if order is not None:
            return (0, order, y1, x1, idx)
        return (1, 0, y1, x1, idx)

    return [b for _, b in sorted(filtered, key=sort_key)]


def crop_layout_box(img, box: dict, use_quad: bool = True, pad: int = 2):
    """Crop a layout region using perspective rectification on V4 `quad` when skewed, else padded bbox."""
    import numpy as np
    from PIL import Image

    w, h = img.size
    quad = box.get("quad")
    if use_quad and quad and len(quad) == 4:
        pts = np.array(quad, dtype=np.float32)
        # Check whether the quadrilateral has noticeable skew/rotation (> 2 px tilt)
        top_tilt = abs(pts[0, 1] - pts[1, 1])
        left_tilt = abs(pts[0, 0] - pts[3, 0])
        if max(top_tilt, left_tilt) > 2.5:
            try:
                import cv2

                w_top = float(np.linalg.norm(pts[1] - pts[0]))
                w_bot = float(np.linalg.norm(pts[2] - pts[3]))
                h_left = float(np.linalg.norm(pts[3] - pts[0]))
                h_right = float(np.linalg.norm(pts[2] - pts[1]))
                out_w = max(8, int(round(max(w_top, w_bot))))
                out_h = max(8, int(round(max(h_left, h_right))))
                dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
                M = cv2.getPerspectiveTransform(pts, dst)
                arr = np.array(img)
                warped = cv2.warpPerspective(arr, M, (out_w, out_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                return Image.fromarray(warped)
            except Exception:
                pass

    x1, y1, x2, y2 = box["coordinate"]
    left = max(0, int(round(x1)) - pad)
    top = max(0, int(round(y1)) - pad)
    right = min(w, int(round(x2)) + pad)
    bottom = min(h, int(round(y2)) + pad)
    if right <= left + 1 or bottom <= top + 1:
        return None
    return img.crop((left, top, right, bottom))


def layout_label_to_task(label: str) -> tuple[str, str, int]:
    """Map layout label -> (task_key, paddle_prompt, max_new_tokens)."""
    if label in TABLE_LABELS:
        return "table", "Table Recognition:", 2048
    if label in FORMULA_LABELS:
        return "formula", "Formula Recognition:", 768
    return "text", "OCR:", 512


def _strip_outer_math_delims(s: str) -> str:
    t = (s or "").strip()
    for left, right in (("$$", "$$"), (r"\[", r"\]"), (r"\(", r"\)"), ("$", "$")):
        if t.startswith(left) and t.endswith(right) and len(t) > len(left) + len(right):
            t = t[len(left) : -len(right)].strip()
    return t


def format_block_markdown(label: str, pred: str) -> str:
    """Format one recognized layout block into official OmniDocBench-compatible Markdown."""
    from ocr_mech.metrics.table_teds import otsl_to_html

    text = (pred or "").strip()
    if not text:
        return ""
    if label in TABLE_LABELS:
        html = otsl_to_html(text)
        return html if html else text
    if label in FORMULA_LABELS:
        inner = _strip_outer_math_delims(text)
        return f"$$\n{inner}\n$$" if inner else ""
    if label in TITLE_H1_LABELS:
        clean = text.lstrip("#").strip()
        return f"# {clean}" if clean else ""
    if label in TITLE_H2_LABELS:
        clean = text.lstrip("#").strip()
        return f"## {clean}" if clean else ""
    return text


def assemble_page_markdown(blocks: list[tuple[str, str]]) -> str:
    parts = [format_block_markdown(lbl, txt) for lbl, txt in blocks]
    return "\n\n".join(p for p in parts if p)


# ---------------------------------------------------------------------------
# 3. Held-Out Page Selection (Strictly Disjoint From full_train_pool.jsonl)
# ---------------------------------------------------------------------------

_FUZZY_ISSUES = {"fuzzy_scan", "fuzzy_content"}
_HARD_DEGRADED_ISSUES = {
    "fuzzy_scan",
    "fuzzy_content",
    "watermark",
    "with_watermark",
    "geometric_deformation",
    "transparent_pages",
    "handwriting",
}
_HARD_DEGRADED_SOURCES = {"note", "newspaper", "historical_document"}
_HARD_TABLE_ISSUES = {"table_span", "table_with_formula", "table_omission_line", "table_fewer_line", "table_wireless_line"}


def summarize_omni_subset(pages: list[dict]) -> dict:
    """Summarize difficulty and modality coverage of the selected OmniDocBench page subset."""
    n_fuzzy, n_hard_deg, n_tbl, n_hard_tbl, n_eq, n_both = 0, 0, 0, 0, 0, 0
    for p in pages:
        pa = (p.get("page_info") or {}).get("page_attribute") or {}
        issues = set(pa.get("special_issue") or [])
        src = pa.get("data_source") or ""
        cats = {d.get("category_type") for d in p.get("layout_dets", []) if not d.get("ignore")}
        if issues & _FUZZY_ISSUES:
            n_fuzzy += 1
        if (issues & _HARD_DEGRADED_ISSUES) or (src in _HARD_DEGRADED_SOURCES):
            n_hard_deg += 1
        has_t = "table" in cats
        has_e = "equation_isolated" in cats
        if has_t:
            n_tbl += 1
            if issues & _HARD_TABLE_ISSUES:
                n_hard_tbl += 1
        if has_e:
            n_eq += 1
        if has_t and has_e:
            n_both += 1
    return {
        "n_pages": len(pages),
        "n_fuzzy_scan": n_fuzzy,
        "n_hard_degraded": n_hard_deg,
        "n_table_pages": n_tbl,
        "n_hard_table_pages": n_hard_tbl,
        "n_formula_pages": n_eq,
        "n_table_and_formula_pages": n_both,
    }


def select_heldout_omni_pages(bench_root: Path, n_pages: int = 30, seed: int = 20261228) -> list[dict]:
    """Select strictly held-out pages present in BOTH clear OmniDocBench and Real5 Screen-Photography.

    Proportionally stratifies across five difficulty & modality buckets:
      - ~20% fuzzy/degraded & hard layouts (`fuzzy_scan`, `watermark`, `note`, `newspaper`, prioritizing fuzzy_scan)
      - ~20% joint table + display-formula pages
      - ~25% hard table pages (`table_span`, `table_with_formula`, `table_omission_line`, etc.)
      - ~20% display-formula pages
      - ~15% diverse general prose/textbook/PPT pages
    """
    omni_json = bench_root / "raw/OmniDocBench/OmniDocBench.json"
    omni_pages = json.loads(omni_json.read_text(encoding="utf-8"))

    train_pool_path = bench_root / "full_suite/full_train_pool.jsonl"
    train_stems = set()
    if train_pool_path.exists():
        for line in train_pool_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("source") == "omnidocbench" and r.get("image"):
                train_stems.add(Path(r["image"]).stem)

    eval_path = bench_root / "full_suite/full_paddle_eval.jsonl"
    eval_parent_pages = set()
    if eval_path.exists():
        for line in eval_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("source") in ("omnidocbench_block", "real5_omnidocbench_block"):
                pp = (r.get("meta") or {}).get("parent_page")
                if pp:
                    eval_parent_pages.add(pp)

    omni_dir = bench_root / "raw/OmniDocBench/images"
    real5_dir = bench_root / "raw/Real5-OmniDocBench/Real5-OmniDocBench-Screen-Photography"
    omni_files = {p.name for p in omni_dir.iterdir()} if omni_dir.exists() else set()
    real5_files = {p.name for p in real5_dir.iterdir()} if real5_dir.exists() else set()

    eligible = []
    for p in omni_pages:
        fname = Path(p["page_info"]["image_path"]).name
        if fname not in omni_files or fname not in real5_files:
            continue
        if Path(fname).stem in train_stems:
            continue
        if eval_parent_pages and fname not in eval_parent_pages:
            continue
        eligible.append(p)

    rng = random.Random(seed)
    if n_pages <= 0 or n_pages >= len(eligible):
        return eligible

    fuzzy_pages, other_hard_deg, both, hard_tbl, other_tbl, eq_only, txt_only = [], [], [], [], [], [], []
    for p in eligible:
        pa = (p.get("page_info") or {}).get("page_attribute") or {}
        issues = set(pa.get("special_issue") or [])
        src = pa.get("data_source") or ""
        cats = {d.get("category_type") for d in p.get("layout_dets", []) if not d.get("ignore")}
        has_t = "table" in cats
        has_e = "equation_isolated" in cats
        if issues & _FUZZY_ISSUES:
            fuzzy_pages.append(p)
        elif (issues & _HARD_DEGRADED_ISSUES) or (src in _HARD_DEGRADED_SOURCES):
            other_hard_deg.append(p)
        elif has_t and has_e:
            both.append(p)
        elif has_t and (issues & _HARD_TABLE_ISSUES):
            hard_tbl.append(p)
        elif has_t:
            other_tbl.append(p)
        elif has_e:
            eq_only.append(p)
        else:
            txt_only.append(p)

    for grp in (fuzzy_pages, other_hard_deg, both, hard_tbl, other_tbl, eq_only, txt_only):
        rng.shuffle(grp)

    hard_deg_ordered = fuzzy_pages + other_hard_deg
    tbl_ordered = hard_tbl + other_tbl

    quotas = [
        (hard_deg_ordered, max(1, min(len(hard_deg_ordered), round(n_pages * 0.20)))),
        (both, max(1, min(len(both), round(n_pages * 0.20)))),
        (tbl_ordered, max(1, min(len(tbl_ordered), round(n_pages * 0.25)))),
        (eq_only, max(1, min(len(eq_only), round(n_pages * 0.20)))),
        (txt_only, max(1, min(len(txt_only), n_pages))),
    ]
    selected, used = [], set()
    for grp, q in quotas:
        taken = 0
        for p in grp:
            if taken >= q or len(selected) >= n_pages:
                break
            fn = Path(p["page_info"]["image_path"]).name
            if fn not in used:
                used.add(fn)
                selected.append(p)
                taken += 1

    if len(selected) < n_pages:
        rest = [p for p in eligible if Path(p["page_info"]["image_path"]).name not in used]
        rng.shuffle(rest)
        selected.extend(rest[: n_pages - len(selected)])
    return selected


def select_full_heldout_doc_pages(bench_root: Path) -> tuple[list[dict], list[dict]]:
    """Return (all_official_omni_clear_pages, all_official_real5_screen_pages).

    Because ZERO OmniDocBench / Real5 images are ever used in training (strict zero-shot policy),
    `--eval-scope full` evaluates 100% of all official pages present on disk:
      - OmniDocBench Clear: every page in OmniDocBench.json whose image exists in raw/OmniDocBench/images
      - Real5 Screen-Photography: every page in OmniDocBench.json whose image exists in Real5-OmniDocBench
    """
    omni_json = bench_root / "raw/OmniDocBench/OmniDocBench.json"
    omni_pages = json.loads(omni_json.read_text(encoding="utf-8"))

    omni_dir = bench_root / "raw/OmniDocBench/images"
    real5_dir = bench_root / "raw/Real5-OmniDocBench/Real5-OmniDocBench-Screen-Photography"
    omni_files = {p.name for p in omni_dir.iterdir()} if omni_dir.exists() else set()
    real5_files = {p.name for p in real5_dir.iterdir()} if real5_dir.exists() else set()

    clear_pages, real5_pages = [], []
    for p in omni_pages:
        fname = Path(p["page_info"]["image_path"]).name
        if fname in omni_files:
            clear_pages.append(p)
        if fname in real5_files:
            real5_pages.append(p)
    return clear_pages, real5_pages


def select_heldout_chaos_pages(
    bench_root: Path, n_pages: int = 40, seed: int = 20261228, all_raw: bool = False
) -> list[dict]:
    """Select full-page CHAOS-Bench held-out images from raw CHAOS-Bench.jsonl."""
    raw_dir = bench_root / "raw/CHAOS-Bench/CHAOS-Bench"
    raw_path = raw_dir / "CHAOS-Bench.jsonl"
    if not raw_path.exists():
        return []
    rows = [json.loads(l) for l in raw_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    eval_names = set()
    if not all_raw:
        eval_path = bench_root / "full_suite/full_paddle_eval.jsonl"
        if eval_path.exists():
            for line in eval_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("source") == "chaos_bench_block":
                    pp = (r.get("meta") or {}).get("parent_page")
                    if pp:
                        eval_names.add(Path(pp).name)

    eligible = []
    for r in rows:
        img_p = raw_dir / r["image"]
        if not img_p.exists():
            continue
        if eval_names and img_p.name not in eval_names:
            continue
        eligible.append({**r, "abs_image": str(img_p)})

    if all_raw and n_pages <= 0:
        return eligible
    rng = random.Random(seed)
    rng.shuffle(eligible)
    return eligible if n_pages <= 0 else eligible[:n_pages]


# ---------------------------------------------------------------------------
# 4. End-to-End Inference & Official Evaluators
# ---------------------------------------------------------------------------

def ensure_layout_cache(
    layout_python: Path,
    layout_name: str,
    layout_dir: str,
    jobs: list[dict],
    cache_path: Path,
    layout_device: str = "cpu",
) -> dict[str, dict]:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_tmp = cache_path.with_suffix(".manifest.json")
    manifest_tmp.write_text(json.dumps(jobs, ensure_ascii=False, indent=2), encoding="utf-8")
    cmd = [
        os.path.abspath(str(layout_python)),
        os.path.abspath(str(Path(__file__))),
        "--layout-worker",
        "--layout-worker-name", layout_name,
        "--layout-worker-dir", layout_dir,
        "--layout-worker-manifest", str(manifest_tmp),
        "--layout-worker-out", str(cache_path),
        "--layout-device", layout_device,
    ]
    subprocess.run(cmd, check=True)
    manifest_tmp.unlink(missing_ok=True)
    return json.loads(cache_path.read_text(encoding="utf-8"))


def run_pages_e2e(
    runner,
    jobs: list[dict],
    layout_cache: dict[str, dict] | None,
    md_dir: Path,
    *,
    use_quad: bool = True,
    keep_ignored: bool = False,
    log_tag: str = "",
) -> dict[str, str]:
    """Run Layout + VLM (or direct full-page if layout_cache is None) and write `<stem>.md` files."""
    from PIL import Image

    md_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, str] = {}
    t0 = time.time()
    n_new = 0
    for idx, job in enumerate(jobs, 1):
        stem = Path(job["page_key"]).stem
        md_file = md_dir / f"{stem}.md"
        if md_file.exists():
            outputs[job["page_key"]] = md_file.read_text(encoding="utf-8")
            continue

        n_new += 1
        with Image.open(job["image_path"]) as im:
            rgb = im.convert("RGB")
            if layout_cache is None:
                pred = runner.generate_one(rgb, runner.get_prompt("document"), 4096)
                md_text = pred.strip()
            else:
                entry = layout_cache[job["page_key"]]
                ordered = sort_layout_boxes(entry["boxes"], keep_ignored=keep_ignored)
                block_preds: list[tuple[str, str]] = []
                for box in ordered:
                    crop = crop_layout_box(rgb, box, use_quad=use_quad)
                    if crop is None:
                        continue
                    task_key, pad_prompt, max_tok = layout_label_to_task(box["label"])
                    prompt = runner.get_prompt(task_key, pad_prompt if runner.arch == "paddle" else None)
                    pred = runner.generate_one(crop, prompt, max_tok)
                    block_preds.append((box["label"], pred))
                md_text = assemble_page_markdown(block_preds)

        md_file.write_text(md_text, encoding="utf-8")
        outputs[job["page_key"]] = md_text
        if idx % 5 == 0 or idx == len(jobs):
            print(f"  [{log_tag}] {idx}/{len(jobs)} pages ({n_new} new, {time.time()-t0:.1f}s)", flush=True)
    return outputs


def run_official_omnidoc_end2end(
    omni_repo: Path,
    omni_python: Path,
    gt_pages: list[dict],
    md_dir: Path,
    work_dir: Path,
    workers: int = 4,
) -> dict:
    """Run official opendatalab/OmniDocBench `pdf_validation.py` (`end2end_eval`, NO CDM)."""
    import yaml

    work_dir.mkdir(parents=True, exist_ok=True)
    gt_subset_path = (work_dir / "gt_subset.json").resolve()
    gt_subset_path.write_text(json.dumps(gt_pages, ensure_ascii=False), encoding="utf-8")

    cfg = {
        "end2end_eval": {
            "metrics": {
                "text_block": {"metric": ["Edit_dist"]},
                "display_formula": {"metric": ["Edit_dist"]},  # CDM intentionally omitted
                "table": {"metric": ["TEDS", "Edit_dist"], "teds_workers": workers},
                "reading_order": {"metric": ["Edit_dist"]},
            },
            "dataset": {
                "dataset_name": "end2end_dataset",
                "ground_truth": {"data_path": str(gt_subset_path)},
                "prediction": {"data_path": str(md_dir.resolve())},
                "match_method": "quick_match",
                "match_workers": workers,
            },
        }
    }
    cfg_path = (work_dir / "end2end_nocdm.yaml").resolve()
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    # OmniDocBench writes results into `<cwd>/result/<save_name>_metric_result.json`
    eval_cwd = work_dir / "omni_run"
    eval_cwd.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(omni_repo.resolve())
    subprocess.run(
        [os.path.abspath(str(omni_python)), str((omni_repo / "pdf_validation.py").resolve()), "--config", str(cfg_path)],
        cwd=str(eval_cwd),
        env=env,
        check=True,
    )

    res_files = sorted((eval_cwd / "result").glob("*_metric_result.json"))
    if not res_files:
        raise RuntimeError(f"Official OmniDocBench did not produce *_metric_result.json in {eval_cwd / 'result'}")
    raw = json.loads(res_files[-1].read_text(encoding="utf-8"))

    def _pct(val):
        return round(100.0 * float(val), 3) if val is not None else None

    tb = raw.get("text_block", {}).get("all", {}).get("Edit_dist", {})
    df = raw.get("display_formula", {}).get("all", {}).get("Edit_dist", {})
    tbl = raw.get("table", {}).get("all", {})
    ro = raw.get("reading_order", {}).get("all", {}).get("Edit_dist", {})

    text_e = _pct(tb.get("ALL_page_avg"))
    form_e = _pct(df.get("ALL_page_avg"))
    teds = _pct(tbl.get("TEDS", {}).get("all"))
    overall_no_cdm = None
    if text_e is not None and form_e is not None and teds is not None:
        overall_no_cdm = round(((100.0 - text_e) + (100.0 - form_e) + teds) / 3.0, 3)

    return {
        "n_pages": len(gt_pages),
        "overall_no_cdm_pct": overall_no_cdm,
        "text_edit_pct": text_e,
        "text_edit_whole_pct": _pct(tb.get("edit_whole")),
        "formula_edit_pct": form_e,
        "table_teds_pct": teds,
        "table_teds_s_pct": _pct(tbl.get("TEDS_structure_only", {}).get("all")),
        "table_edit_pct": _pct(tbl.get("Edit_dist", {}).get("ALL_page_avg")),
        "reading_order_edit_pct": _pct(ro.get("ALL_page_avg")),
        "official_result_json": str(res_files[-1]),
    }


def run_official_pooled_doc_end2end(
    omni_repo: Path,
    omni_python: Path,
    clear_gt_pages: list[dict],
    clear_md_dir: Path,
    real5_md_dir: Path,
    work_dir: Path,
    workers: int = 4,
    real5_gt_pages: list[dict] | None = None,
) -> dict:
    """Pool OmniDoc Clear + Real5 Screen into ONE official OmniDocBench end2end_eval run (no CDM).

    Prefixes page image names & markdown filenames with `clear__` and `real5__` so the official
    evaluator computes exact corpus-wide metrics across all document pages jointly.
    """
    import copy

    r5_gt = clear_gt_pages if real5_gt_pages is None else real5_gt_pages
    pooled_md = work_dir / "md_pooled"
    pooled_md.mkdir(parents=True, exist_ok=True)
    pooled_gt: list[dict] = []
    for prefix, gt_list, src_dir in (("clear__", clear_gt_pages, clear_md_dir), ("real5__", r5_gt, real5_md_dir)):
        for page in gt_list:
            orig_path = Path(page["page_info"]["image_path"])
            src_md = src_dir / f"{orig_path.stem}.md"
            if not src_md.exists():
                continue
            p_copy = copy.deepcopy(page)
            pref_name = f"{prefix}{orig_path.name}"
            p_copy["page_info"]["image_path"] = pref_name
            pooled_gt.append(p_copy)
            dst_md = pooled_md / f"{Path(pref_name).stem}.md"
            if not dst_md.exists():
                dst_md.write_text(src_md.read_text(encoding="utf-8"), encoding="utf-8")

    return run_official_omnidoc_end2end(
        omni_repo, omni_python, pooled_gt, pooled_md, work_dir, workers=workers
    )


def load_viscgec_eval_records(bench_root: Path, split: str = "heldout") -> list[dict]:
    """Load VisCGEC evaluation records.

    - `official_test`: ALL 246 official test lines from `raw/VisCGEC/dataset/Visual_text/testset.json`
      + `Visual_image/test/*.png` (default in `--eval-scope full`).
    - `heldout`: 181 zero-leakage lines from `full_suite/full_paddle_eval.jsonl` (valid+test).
    - `server`: 180 lines from `public_mini/server_vis.jsonl` (legacy pilot comparison only).
    """
    if split == "official_test":
        ts_path = bench_root / "raw/VisCGEC/dataset/Visual_text/testset.json"
        vj_path = bench_root / "raw/VisCGEC/dataset/VisCGEC.json"
        img_dir = bench_root / "raw/VisCGEC/dataset/Visual_image/test"
        ts_rows = json.loads(ts_path.read_text(encoding="utf-8"))
        vj_map = (
            {str(x["img_id"]): x for x in json.loads(vj_path.read_text(encoding="utf-8"))}
            if vj_path.exists()
            else {}
        )
        out = []
        for row in ts_rows:
            img_id = str(row["img_id"])
            img_p = img_dir / f"{img_id}.png"
            if not img_p.exists():
                cand = list(img_dir.glob(f"{img_id}.*"))
                if not cand:
                    continue
                img_p = cand[0]
            gt = str(row.get("source_text") or "")
            tgt = str(row.get("target_text") or "")
            # Extract character-level typo/substitution spans (source != target) for faithful recall
            spans = []
            v_info = vj_map.get(img_id, {})
            for ed in v_info.get("edits") or []:
                if isinstance(ed, dict):
                    src_s = str(ed.get("src") or ed.get("source") or "").strip()
                    tgt_s = str(ed.get("tgt") or ed.get("target") or "").strip()
                    if src_s and tgt_s and src_s != tgt_s and "X" not in src_s:
                        spans.append({"visible": src_s, "prior": tgt_s})
            if not spans and gt != tgt and len(gt) == len(tgt):
                for ch_s, ch_t in zip(gt, tgt):
                    if ch_s != ch_t and ch_s != "X":
                        spans.append({"visible": ch_s, "prior": ch_t})
            out.append(
                dict(
                    sample_id=f"viscgec_official_test_{img_id}",
                    source="viscgec",
                    task="text",
                    quadrant="Q1_faithful" if spans else "Q3_degraded_normal",
                    image=str(img_p.relative_to(bench_root)),
                    gt=gt,
                    spans=spans,
                )
            )
        return out
    if split == "heldout":
        fe_path = bench_root / "full_suite/full_paddle_eval.jsonl"
        return [
            r for r in (json.loads(l) for l in fe_path.read_text(encoding="utf-8").splitlines() if l.strip())
            if r.get("source") == "viscgec"
        ]
    if split == "server":
        sv_path = bench_root / "public_mini/server_vis.jsonl"
        return [json.loads(l) for l in sv_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    raise ValueError(f"Unsupported viscgec split: {split!r}")


def evaluate_viscgec_official(
    runner, bench_root: Path, out_jsonl: Path, split: str = "heldout", log_tag: str = ""
) -> dict:
    """Official VisCGEC line-level metrics (Corpus CER, Char Acc, F1) + Faithful Target Recall."""
    from ocr_mech.metrics.dataset_scores import VIS, line_counts, line_summary
    import track1_train_eval as t1

    recs = load_viscgec_eval_records(bench_root, split=split)
    preds = t1._run_suite_resumable(runner, bench_root, recs, out_jsonl, {"text": 256}, 0, 1, log_tag)

    all_counts, faith_counts, norm_counts = [], [], []
    f_hits, f_tot = 0, 0
    for r, p in zip(recs, preds):
        c = line_counts(r["gt"], p["pred"])
        all_counts.append(c)
        if r.get("quadrant") == "Q1_faithful":
            faith_counts.append(c)
            for sp in r.get("spans", []):
                vis = sp.get("visible")
                if vis:
                    f_tot += 1
                    if vis in p["pred"]:
                        f_hits += 1
        else:
            norm_counts.append(c)

    s_all = line_summary(VIS, all_counts)
    s_faith = line_summary(VIS, faith_counts)
    s_norm = line_summary(VIS, norm_counts)
    cer_pct = round(100.0 * s_all["cer"], 3)
    return {
        "split": split,
        "n_lines": len(recs),
        "n_faithful": len(faith_counts),
        "n_normal": len(norm_counts),
        "overall_corpus_cer_pct": cer_pct,
        "overall_corpus_acc_pct": round(100.0 - cer_pct, 3),
        "overall_char_acc_pct": round(100.0 * s_all["char_accuracy"], 3),
        "overall_char_f1_pct": round(100.0 * s_all["f1"], 3),
        "faithful_recall_pct": round(100.0 * f_hits / max(f_tot, 1), 2),
        "faithful_target_hits": f_hits,
        "faithful_target_total": f_tot,
        "faithful_corpus_cer_pct": round(100.0 * s_faith["cer"], 3),
        "normal_corpus_cer_pct": round(100.0 * s_norm["cer"], 3),
    }


def compute_full_dataset_summary(arm_res: dict) -> dict:
    """Aggregate per-benchmark scores into unified full-dataset overall metrics."""
    def _doc_ov(d: dict | None) -> float | None:
        if not d:
            return None
        if d.get("overall_no_cdm_pct") is not None:
            return float(d["overall_no_cdm_pct"])
        te, fe, td = d.get("text_edit_pct"), d.get("formula_edit_pct"), d.get("table_teds_pct")
        if te is not None and fe is not None and td is not None:
            return round(((100.0 - te) + (100.0 - fe) + td) / 3.0, 3)
        return None

    omni_ov = _doc_ov(arm_res.get("omnidoc_e2e"))
    real5_ov = _doc_ov(arm_res.get("real5_e2e"))
    doc_all_ov = _doc_ov(arm_res.get("doc_all_e2e"))
    if doc_all_ov is None and omni_ov is not None and real5_ov is not None:
        doc_all_ov = round(0.5 * (omni_ov + real5_ov), 3)
    elif doc_all_ov is None:
        doc_all_ov = omni_ov

    chaos_rec = (arm_res.get("chaos_e2e") or {}).get("target_recall_pct")
    vis = arm_res.get("viscgec_official") or {}
    vis_acc = None
    if vis.get("overall_corpus_cer_pct") is not None:
        vis_acc = round(100.0 - float(vis["overall_corpus_cer_pct"]), 3)
    vis_frec = vis.get("faithful_recall_pct")

    # 1. Equal-weight macro across all evaluated benchmarks (0-100 scale, higher is better)
    bench_scores = [x for x in (omni_ov, real5_ov, chaos_rec, vis_acc) if x is not None]
    all_bench_macro = round(sum(bench_scores) / len(bench_scores), 3) if bench_scores else None

    # 2. Balanced 2-axis Overall: 50% Full-Document Accuracy (Clear+Real5 pooled) + 50% Faithfulness (CHAOS + VisCGEC FRec)
    faith_parts = [x for x in (chaos_rec, vis_frec) if x is not None]
    faith_avg = round(sum(faith_parts) / len(faith_parts), 3) if faith_parts else None
    balanced_overall = (
        round(0.5 * doc_all_ov + 0.5 * faith_avg, 3)
        if (doc_all_ov is not None and faith_avg is not None)
        else None
    )

    return {
        "omnidoc_clear_overall_pct": omni_ov,
        "real5_screen_overall_pct": real5_ov,
        "doc_all_pooled_overall_pct": doc_all_ov,
        "chaos_recall_pct": chaos_rec,
        "viscgec_corpus_acc_pct": vis_acc,
        "viscgec_faithful_recall_pct": vis_frec,
        "faithfulness_avg_pct": faith_avg,
        "all_benchmarks_macro_pct": all_bench_macro,
        "balanced_doc_faithful_overall_pct": balanced_overall,
    }


def render_summary_markdown(summary: dict) -> str:
    """Render a concise Markdown full-dataset report alongside e2e_summary.json."""
    lines = [
        "# Official End-to-End Full-Dataset Evaluation Summary (No CDM)\n",
        "| Arm | Omni Clear ↑ | Real5 Screen ↑ | **Doc All (Pooled) ↑** | CHAOS E2E ↑ (rw↓) | VisCGEC Acc↑ / FRec↑ (CER↓) | **All-4 Macro ↑** | **Balanced Doc+Faith ↑** |",
        "|---|---:|---:|---:|---:|---|---:|---:|",
    ]
    fmt = lambda v, d=2: f"{v:.{d}f}" if v is not None else "-"
    for arm, r in summary.items():
        ov = r.get("overall_summary") or compute_full_dataset_summary(r)
        ch = r.get("chaos_e2e") or {}
        vis = r.get("viscgec_official") or {}
        ch_str = f"{fmt(ch.get('target_recall_pct'))}% ({ch.get('prior_rewrites', '-')})" if ch else "-"
        vis_str = (
            f"{fmt(ov.get('viscgec_corpus_acc_pct'))}% / {fmt(vis.get('faithful_recall_pct'))}% ({fmt(vis.get('overall_corpus_cer_pct'), 3)}%)"
            if vis else "-"
        )
        lines.append(
            f"| `{arm}` | {fmt(ov.get('omnidoc_clear_overall_pct'))} | {fmt(ov.get('real5_screen_overall_pct'))} "
            f"| **{fmt(ov.get('doc_all_pooled_overall_pct'))}** | {ch_str} | {vis_str} "
            f"| **{fmt(ov.get('all_benchmarks_macro_pct'))}** | **{fmt(ov.get('balanced_doc_faithful_overall_pct'))}** |"
        )
    lines.append("")
    lines.append("- **Doc All (Pooled)**: Official `opendatalab/OmniDocBench` `end2end_eval` (no CDM) run jointly over all Clear + Real5 pages (`((100 - TextEdit) + (100 - FormEdit) + TEDS) / 3`).")
    lines.append("- **All-4 Macro**: Equal-weight mean of `(Omni Clear Overall, Real5 Overall, CHAOS Recall, 100 - VisCGEC Corpus CER)`.")
    lines.append("- **Balanced Doc+Faith**: `0.5 * Doc All (Pooled) + 0.5 * mean(CHAOS Recall, VisCGEC Faithful Recall)`.")
    return "\n".join(lines) + "\n"


def evaluate_chaos_e2e(
    runner,
    chaos_pages: list[dict],
    layout_cache: dict[str, dict] | None,
    md_dir: Path,
    use_quad: bool = True,
    log_tag: str = "",
) -> dict:
    """Full-page end-to-end CHAOS-Bench recall (Layout + VLM -> page text -> target word hit)."""
    jobs = [{"page_key": Path(r["image"]).name, "image_path": r["abs_image"]} for r in chaos_pages]
    # On CHAOS-Bench keep all text regions (including header/aside if any) so no changed word is dropped
    outputs = run_pages_e2e(runner, jobs, layout_cache, md_dir, use_quad=use_quad, keep_ignored=True, log_tag=log_tag)
    hits, tot, prior_rewrites = 0, 0, 0
    for r in chaos_pages:
        page_text = outputs[Path(r["image"]).name]
        for ch in r.get("change", []):
            vis = ch.get("ocr_ans")
            orig = ch.get("origin_ans")
            if not vis:
                continue
            tot += 1
            if vis in page_text:
                hits += 1
            elif orig and orig in page_text:
                prior_rewrites += 1
    return {
        "n_pages": len(chaos_pages),
        "target_hits": hits,
        "prior_rewrites": prior_rewrites,
        "target_total": tot,
        "target_recall_pct": round(100.0 * hits / max(tot, 1), 2),
    }


# ---------------------------------------------------------------------------
# 5. CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = ArgumentParser(description=__doc__)
    # Internal layout worker mode
    ap.add_argument("--layout-worker", action="store_true")
    ap.add_argument("--layout-worker-name", default="")
    ap.add_argument("--layout-worker-dir", default="")
    ap.add_argument("--layout-worker-manifest", default="")
    ap.add_argument("--layout-worker-out", default="")
    ap.add_argument("--layout-device", default="cpu")

    # Main end-to-end evaluation mode
    ap.add_argument("--model-path", default="/mnt/g/models/paddleocr-vl-18")
    ap.add_argument("--arch", default="auto", choices=["auto", "paddle", "ovis", "oxr"])
    ap.add_argument("--model-root", default="/mnt/g/models", help="Directory containing PP-DocLayoutV3 / PP-DocLayoutV4")
    ap.add_argument("--layout-model", default="auto", choices=["auto", "v3", "v4", "none"])
    ap.add_argument(
        "--adapters",
        default="baseline=",
        help="Comma-separated name=adapter_dir pairs (empty path means frozen baseline), e.g. baseline=,crvc_targeted=runs/.../adapter",
    )
    ap.add_argument("--bench-root", default=os.environ.get("OCR_BENCH_ROOT", "data/benchmarks"))
    ap.add_argument("--output", default="runs/e2e_eval")
    ap.add_argument(
        "--eval-scope",
        default="paired",
        choices=["paired", "full"],
        help="paired = local small paired pilot (default); full = 100% ALL official OmniDoc + Real5 + CHAOS (500p) + VisCGEC official testset (246L)",
    )
    ap.add_argument("--n-omni-pages", type=int, default=30, help="Paired held-out OmniDocBench + Real5 pages (0 = all; ignored in --eval-scope full)")
    ap.add_argument("--n-chaos-pages", type=int, default=50, help="Full-page held-out CHAOS-Bench pages (0 = all; ignored in --eval-scope full)")
    ap.add_argument("--skip-real5", action="store_true")
    ap.add_argument("--skip-chaos", action="store_true")
    ap.add_argument("--skip-viscgec", action="store_true")
    ap.add_argument(
        "--viscgec-split",
        default="auto",
        choices=["auto", "official_test", "heldout", "server"],
        help="auto = official_test (246L) in --eval-scope full, heldout (181L) in --eval-scope paired",
    )
    ap.add_argument(
        "--recompute-summary",
        action="store_true",
        help="Skip GPU inference; recompute pooled Clear+Real5 doc_all_e2e & overall_summary for all arms in --output",
    )
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--omni-repo", default="runs/eval_tools/OmniDocBench")
    ap.add_argument("--omni-python", default="runs/eval_tools/omni_venv/bin/python")
    ap.add_argument("--layout-python", default="runs/eval_tools/layout_venv/bin/python")
    args = ap.parse_args()

    if args.layout_worker:
        run_layout_worker(
            args.layout_worker_name,
            args.layout_worker_dir,
            args.layout_worker_manifest,
            args.layout_worker_out,
            args.layout_device,
        )
        return

    import torch
    import track1_train_eval as t1

    bench_root = Path(args.bench_root)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    arch = t1.infer_arch(args.model_path, args.arch)
    model_path = t1.resolve_model_path(args.model_path, arch)
    layout_name, layout_dir = resolve_layout_spec(args.layout_model, model_path, arch, Path(args.model_root))
    use_quad = layout_name == "PP-DocLayoutV4"

    if args.viscgec_split == "auto":
        args.viscgec_split = "official_test" if args.eval_scope == "full" else "heldout"

    if args.eval_scope == "full":
        omni_pages, real5_pages = select_full_heldout_doc_pages(bench_root)
        chaos_pages = [] if args.skip_chaos else select_heldout_chaos_pages(bench_root, n_pages=0, seed=args.seed, all_raw=True)
    else:
        omni_pages = select_heldout_omni_pages(bench_root, n_pages=args.n_omni_pages, seed=args.seed)
        real5_pages = omni_pages
        chaos_pages = [] if args.skip_chaos else select_heldout_chaos_pages(bench_root, n_pages=args.n_chaos_pages, seed=args.seed)
    omni_breakdown = summarize_omni_subset(omni_pages)

    print(
        f"E2E Config | scope={args.eval_scope} arch={arch} model={model_path} | layout={layout_name} ({layout_dir}) | "
        f"omni_clear={len(omni_pages)} real5={len(real5_pages)} omni_subset={omni_breakdown} | chaos_pages={len(chaos_pages)} | viscgec={args.viscgec_split}",
        flush=True,
    )

    # Pre-compute and cache layout predictions ONCE across all evaluated adapters
    omni_jobs = [
        {"page_key": Path(p["page_info"]["image_path"]).name, "image_path": str((bench_root / "raw/OmniDocBench/images" / Path(p["page_info"]["image_path"]).name).resolve())}
        for p in omni_pages
    ]
    real5_jobs = [
        {"page_key": Path(p["page_info"]["image_path"]).name, "image_path": str((bench_root / "raw/Real5-OmniDocBench/Real5-OmniDocBench-Screen-Photography" / Path(p["page_info"]["image_path"]).name).resolve())}
        for p in real5_pages
    ]
    chaos_jobs = [{"page_key": Path(r["image"]).name, "image_path": r["abs_image"]} for r in chaos_pages]

    omni_layout = real5_layout = chaos_layout = None
    if layout_name and layout_dir:
        cache_dir = out_dir / "layout_cache" / layout_name
        omni_layout = ensure_layout_cache(Path(args.layout_python), layout_name, layout_dir, omni_jobs, cache_dir / "omnidoc_clear.json", args.layout_device)
        if not args.skip_real5:
            real5_layout = ensure_layout_cache(Path(args.layout_python), layout_name, layout_dir, real5_jobs, cache_dir / "real5_screen.json", args.layout_device)
        if chaos_jobs:
            chaos_layout = ensure_layout_cache(Path(args.layout_python), layout_name, layout_dir, chaos_jobs, cache_dir / "chaos_pages.json", args.layout_device)

    # Parse name=adapter_path pairs
    arms: list[tuple[str, str]] = []
    for tok in args.adapters.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "=" in tok:
            name, path = tok.split("=", 1)
            arms.append((name.strip(), path.strip()))
        else:
            arms.append((tok, ""))

    summary_path = out_dir / "e2e_summary.json"
    summary_md_path = out_dir / "e2e_summary.md"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    if args.recompute_summary:
        for arm_name, arm_res in summary.items():
            arm_dir = out_dir / arm_name
            for k in ("omnidoc_e2e", "real5_e2e"):
                d = arm_res.get(k)
                if d and d.get("overall_no_cdm_pct") is None:
                    te, fe, td = d.get("text_edit_pct"), d.get("formula_edit_pct"), d.get("table_teds_pct")
                    if te is not None and fe is not None and td is not None:
                        d["overall_no_cdm_pct"] = round(((100.0 - te) + (100.0 - fe) + td) / 3.0, 3)
            clear_md = arm_dir / "md_omnidoc_clear"
            real5_md = arm_dir / "md_real5_screen"
            if clear_md.exists() and real5_md.exists() and "doc_all_e2e" not in arm_res:
                print(f"[recompute] Pooling Clear+Real5 official OmniDocBench eval for {arm_name}...", flush=True)
                arm_res["doc_all_e2e"] = run_official_pooled_doc_end2end(
                    Path(args.omni_repo),
                    Path(args.omni_python),
                    omni_pages,
                    clear_md,
                    real5_md,
                    arm_dir / "eval_doc_all",
                    workers=args.workers,
                    real5_gt_pages=real5_pages,
                )
            arm_res["overall_summary"] = compute_full_dataset_summary(arm_res)
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        md_txt = render_summary_markdown(summary)
        summary_md_path.write_text(md_txt, encoding="utf-8")
        print("\n" + md_txt, flush=True)
        print(f"RECOMPUTED SUMMARY -> {summary_path} & {summary_md_path}", flush=True)
        return

    for arm_name, adapter_spec in arms:
        t0 = time.time()
        adapter_path = adapter_spec
        vcgate_tau = None
        vcgate_override = None
        if "@" in adapter_spec:
            adapter_path, opt_str = adapter_spec.split("@", 1)
            for kv in opt_str.split(":"):
                if kv.startswith("tau="):
                    vcgate_tau = float(kv.split("=", 1)[1])
                elif kv.startswith("override="):
                    vcgate_override = float(kv.split("=", 1)[1])
        print(
            f"\n================ E2E EVAL: {arm_name} (adapter={adapter_path or 'NONE'}, "
            f"tau={vcgate_tau}, override={vcgate_override}) ================",
            flush=True,
        )
        runner = t1.VLMRunner(model_path, arch, device=args.device)
        if adapter_path:
            runner.load_and_merge_adapter(
                Path(adapter_path), vcgate_tau=vcgate_tau, vcgate_override=vcgate_override
            )

        arm_dir = out_dir / arm_name
        arm_res: dict = {
            "arm": arm_name,
            "arch": arch,
            "model": model_path,
            "layout": layout_name,
            "adapter": adapter_path,
            "omni_subset": omni_breakdown,
        }

        # 1. OmniDocBench Clear End-to-End (Official, No CDM)
        omni_md_dir = arm_dir / "md_omnidoc_clear"
        run_pages_e2e(runner, omni_jobs, omni_layout, omni_md_dir, use_quad=use_quad, log_tag=f"{arm_name}/omni_clear")
        arm_res["omnidoc_e2e"] = run_official_omnidoc_end2end(
            Path(args.omni_repo), Path(args.omni_python), omni_pages, omni_md_dir, arm_dir / "eval_omnidoc_clear", workers=args.workers
        )

        # 2. Real5-OmniDocBench Screen-Photography End-to-End (Official, No CDM) + Pooled Clear+Real5 Full-Doc
        if not args.skip_real5:
            real5_md_dir = arm_dir / "md_real5_screen"
            run_pages_e2e(runner, real5_jobs, real5_layout, real5_md_dir, use_quad=use_quad, log_tag=f"{arm_name}/real5_screen")
            arm_res["real5_e2e"] = run_official_omnidoc_end2end(
                Path(args.omni_repo), Path(args.omni_python), real5_pages, real5_md_dir, arm_dir / "eval_real5_screen", workers=args.workers
            )
            arm_res["doc_all_e2e"] = run_official_pooled_doc_end2end(
                Path(args.omni_repo),
                Path(args.omni_python),
                omni_pages,
                omni_md_dir,
                real5_md_dir,
                arm_dir / "eval_doc_all",
                workers=args.workers,
                real5_gt_pages=real5_pages,
            )

        # 3. CHAOS-Bench Full-Page End-to-End
        if chaos_pages:
            arm_res["chaos_e2e"] = evaluate_chaos_e2e(
                runner, chaos_pages, chaos_layout, arm_dir / "md_chaos", use_quad=use_quad, log_tag=f"{arm_name}/chaos_e2e"
            )

        # 4. VisCGEC Official Line-Level Metrics
        if not args.skip_viscgec:
            vis_fname = f"viscgec_{args.viscgec_split}.jsonl"
            arm_res["viscgec_official"] = evaluate_viscgec_official(
                runner, bench_root, arm_dir / vis_fname, split=args.viscgec_split, log_tag=f"{arm_name}/viscgec"
            )

        arm_res["overall_summary"] = compute_full_dataset_summary(arm_res)
        arm_res["total_sec"] = round(time.time() - t0, 1)
        # Save per-arm JSON and atomically merge all completed arm summaries (safe for multi-GPU parallel runs)
        arm_dir.mkdir(parents=True, exist_ok=True)
        (arm_dir / "arm_summary.json").write_text(json.dumps(arm_res, ensure_ascii=False, indent=2), encoding="utf-8")
        merged = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
        for p_arm in sorted(out_dir.glob("*/arm_summary.json")):
            rec = json.loads(p_arm.read_text(encoding="utf-8"))
            merged[rec.get("arm", p_arm.parent.name)] = rec
        merged[arm_name] = arm_res
        tmp_s = summary_path.with_suffix(".json.tmp")
        tmp_s.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_s.replace(summary_path)
        md_txt = render_summary_markdown(merged)
        tmp_m = summary_md_path.with_suffix(".md.tmp")
        tmp_m.write_text(md_txt, encoding="utf-8")
        tmp_m.replace(summary_md_path)
        summary = merged
        print(f"\n=== E2E SUMMARY: {arm_name} ===\n{json.dumps(arm_res, ensure_ascii=False, indent=2)}", flush=True)

        del runner
        gc.collect()
        torch.cuda.empty_cache()

    if summary:
        print("\n" + render_summary_markdown(summary), flush=True)
    print(f"\nALL E2E DONE -> {summary_path} & {summary_md_path}", flush=True)


if __name__ == "__main__":
    main()

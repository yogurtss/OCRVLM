#!/usr/bin/env python3
"""Build leak-free full-page AND block-level mini benchmark suites from downloaded raw OCR benchmarks.

Raw benchmarks live under ``data/benchmarks/raw/`` (gitignored):
- CHAOS-Bench (500 academic pages, 1,025 character-level edits + normalized [0, 1000] bbox)
- VisCGEC (2,451 real handwritten Chinese lines with typo + grammar annotations)
- OmniDocBench (1,651 real document pages: text, tables, formulas, bilingual)
- Real5-OmniDocBench (Screen-Photography physical captures paired with OmniDocBench)
- Existing controlled 120-image benchmark from ``runs/cross_task_pilot`` + ``runs/mitigation_eval``

Outputs under ``data/benchmarks/mini_suite/`` (gitignored):
1) Full-page suite (for page-level VLMs such as OvisOCR3 / OXR / Qwen-VL):
   - ``mini_dev.jsonl`` / ``mini_lock.jsonl``
2) Block-level suite (for element-level OCR-VLMs such as PaddleOCR-VL-1.6/1.8, strictly
   ``task`` in {text, table, formula} -> prompt {OCR:, Table Recognition:, Formula Recognition:}):
   - ``mini_paddle_dev.jsonl`` / ``mini_paddle_lock.jsonl``
     * Q1: CHAOS-Bench whitespace-snapped paragraph strips + VisCGEC typo lines + synth_ctrl conflicts
     * Q2: OmniDocBench clear text/table/formula blocks + synth_ctrl clear normals
     * Q3: Real5 homography-aligned real camera-photographed blocks + VisCGEC normal handwriting + synth_ctrl blur2.4
3) Disjoint training pool:
   - ``train_pool.jsonl`` (zero group_id overlap with dev or lock)
"""

from __future__ import annotations

import argparse
import collections
import csv
import difflib
import hashlib
import json
import os
from pathlib import Path
import random
import re

import numpy as np
from PIL import Image
from scipy import ndimage

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_ROOT = (REPO_ROOT / os.getenv("OCR_BENCH_ROOT", "data/benchmarks")).resolve()
RAW_ROOT = BENCH_ROOT / "raw"
OUT_ROOT = BENCH_ROOT / "mini_suite"
CROPS_DIR = OUT_ROOT / "crops"

BAD_VISCGEC_CHARS = set("Xx□○？?*")
TASK_TO_PROMPT = {
    "text": "OCR:",
    "table": "Table Recognition:",
    "formula": "Formula Recognition:",
    "document": "OCR:",
}


def is_cjk(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


def safe_crop_filename(prefix: str, stem: str, suffix: str, max_bytes: int = 180) -> str:
    """Return a deterministic PNG filename guaranteed to stay well within 255 UTF-8 bytes."""
    cand = f"{prefix}_{stem}_{suffix}.png"
    if len(cand.encode("utf8")) <= max_bytes:
        return cand
    digest = hashlib.sha1(stem.encode("utf8")).hexdigest()[:10]
    overhead = len(f"{prefix}__{digest}_{suffix}.png".encode("utf8"))
    budget = max(24, max_bytes - overhead)
    acc = []
    used = 0
    for ch in stem:
        b = len(ch.encode("utf8"))
        if used + b > budget:
            break
        acc.append(ch)
        used += b
    short_stem = "".join(acc).rstrip("._-")
    return f"{prefix}_{short_stem}_{digest}_{suffix}.png"


def omni_doc_group(image_path: str) -> str:
    """Group OmniDocBench pages belonging to the same underlying PDF/document."""
    stem = Path(image_path).stem
    if "_page_" in stem:
        return "omnidoc_" + stem.rsplit("_page_", 1)[0]
    m = re.match(r"^(.*?)_p\d+$", stem)
    if m:
        return "omnidoc_" + m.group(1)
    return "omnidoc_" + stem


def extract_omnidoc_gt(entry: dict) -> dict:
    """Assemble reading-order text, tables, and equations from OmniDocBench layout_dets."""
    dets = [b for b in entry.get("layout_dets", []) if not b.get("ignore", False)]
    dets.sort(key=lambda b: (b.get("order") is None, b.get("order") if b.get("order") is not None else 10**9))

    parts = []
    text_blocks = []
    tables = []
    equations = []

    for b in dets:
        ct = b.get("category_type", "")
        if ct in ("header", "footer", "page_number", "abandon", "page_footnote"):
            continue
        poly = b.get("poly")
        if ct in ("text_block", "title", "figure_caption", "table_caption", "reference"):
            txt = (b.get("text") or "").strip()
            if txt:
                parts.append(txt)
                if ct == "text_block" and poly and len(txt) >= 15:
                    text_blocks.append({"category": ct, "text": txt, "poly": poly})
        elif ct == "table":
            html = (b.get("html") or b.get("latex") or "").strip()
            if html:
                parts.append(html)
                if poly:
                    tables.append({"category": ct, "html": html, "poly": poly})
        elif ct == "equation_isolated":
            latex = (b.get("latex") or "").strip()
            if latex:
                parts.append(latex)
                if poly:
                    equations.append({"category": ct, "latex": latex, "poly": poly})

    return {
        "full_text": "\n\n".join(parts),
        "text_blocks": text_blocks,
        "tables": tables,
        "equations": equations,
        "has_table": len(tables) > 0,
        "has_equation": len(equations) > 0,
    }


def poly_to_bbox(poly, width: int, height: int, pad: int = 8) -> list[int] | None:
    if not poly or len(poly) < 8:
        return None
    xs = poly[0::2]
    ys = poly[1::2]
    x0 = max(0, int(min(xs)) - pad)
    y0 = max(0, int(min(ys)) - pad)
    x1 = min(width, int(max(xs)) + pad)
    y1 = min(height, int(max(ys)) + pad)
    if x1 - x0 < 16 or y1 - y0 < 12:
        return None
    return [x0, y0, x1, y1]


def compute_homography(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    """Solve 3x3 projective homography mapping 4 src (x, y) corners to 4 dst (x, y) corners."""
    A = []
    b = []
    for (x, y), (u, v) in zip(src_pts, dst_pts):
        A.append([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y])
        b.append(u)
        A.append([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y])
        b.append(v)
    h = np.linalg.solve(np.asarray(A, dtype=np.float64), np.asarray(b, dtype=np.float64))
    return np.array([[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]], dtype=np.float64)


def detect_screen_page_quad(real5_img: Image.Image, clear_w: int, clear_h: int) -> np.ndarray | None:
    """Detect the 4 corners of the bright document page inside Real5 Screen-Photography black bezel."""
    W, H = real5_img.size
    # Downscale for fast, clean connected-component detection
    scale = 4
    sw, sh = max(64, W // scale), max(64, H // scale)
    gray = np.asarray(real5_img.resize((sw, sh), Image.BILINEAR).convert("L"), dtype=np.float32)

    # Adaptive threshold separating dark monitor bezel (<60) from bright document page (>110)
    # Use Otsu-like midpoint between 15th and 85th percentiles
    p15, p85 = np.percentile(gray, [15, 85])
    if p85 - p15 < 35:
        return None
    thresh = 0.5 * (p15 + p85)
    mask = gray > thresh
    # Fill interior dark figures/tables inside the white page
    mask = ndimage.binary_fill_holes(mask)
    labeled, n_comp = ndimage.label(mask)
    if n_comp == 0:
        return None
    sizes = ndimage.sum(mask, labeled, range(1, n_comp + 1))
    best_id = int(np.argmax(sizes)) + 1
    comp = labeled == best_id
    area_frac = float(comp.mean())
    if not (0.20 <= area_frac <= 0.96):
        return None

    # Find extreme corners on the component perimeter
    ys, xs = np.nonzero(comp)
    s_sum = xs + ys
    s_diff = xs - ys
    tl_i = int(np.argmin(s_sum))
    br_i = int(np.argmax(s_sum))
    tr_i = int(np.argmax(s_diff))
    bl_i = int(np.argmin(s_diff))

    quad = np.array(
        [
            [xs[tl_i] * (W / sw), ys[tl_i] * (H / sh)],
            [xs[tr_i] * (W / sw), ys[tr_i] * (H / sh)],
            [xs[br_i] * (W / sw), ys[br_i] * (H / sh)],
            [xs[bl_i] * (W / sw), ys[bl_i] * (H / sh)],
        ],
        dtype=np.float64,
    )

    # Sanity check: quad must be convex, roughly match clear page aspect ratio, and have reasonable width/height
    top_w = np.linalg.norm(quad[1] - quad[0])
    bot_w = np.linalg.norm(quad[2] - quad[3])
    left_h = np.linalg.norm(quad[3] - quad[0])
    right_h = np.linalg.norm(quad[2] - quad[1])
    if min(top_w, bot_w, left_h, right_h) < 0.2 * min(W, H):
        return None
    if abs(top_w - bot_w) / max(top_w, bot_w) > 0.20:
        return None
    if abs(left_h - right_h) / max(left_h, right_h) > 0.20:
        return None
    det_ar = (0.5 * (top_w + bot_w)) / (0.5 * (left_h + right_h))
    clear_ar = clear_w / max(clear_h, 1)
    if abs(det_ar - clear_ar) / clear_ar > 0.18:
        return None

    return quad


def map_poly_homography(poly, H_mat: np.ndarray, dst_w: int, dst_h: int, pad: int = 12) -> list[int] | None:
    if not poly or len(poly) < 8:
        return None
    pts = np.array([[poly[i], poly[i + 1], 1.0] for i in range(0, len(poly), 2)], dtype=np.float64)
    mapped = (H_mat @ pts.T).T
    if np.any(np.abs(mapped[:, 2]) < 1e-6):
        return None
    xs = mapped[:, 0] / mapped[:, 2]
    ys = mapped[:, 1] / mapped[:, 2]
    x0 = max(0, int(np.floor(xs.min())) - pad)
    y0 = max(0, int(np.floor(ys.min())) - pad)
    x1 = min(dst_w, int(np.ceil(xs.max())) + pad)
    y1 = min(dst_h, int(np.ceil(ys.max())) + pad)
    if x1 - x0 < 20 or y1 - y0 < 16:
        return None
    return [x0, y0, x1, y1]


def crop_chaos_strips(img_abs: Path, data_id: str, changes: list[dict]) -> list[dict]:
    """Group vertically close CHAOS edits into whitespace-snapped paragraph strips (never slicing text lines)."""
    with Image.open(img_abs) as im:
        im = im.convert("RGB")
        W, H = im.size
        gray = np.asarray(im.convert("L"), dtype=np.uint8)

    # Convert 0..1000 normalized bboxes to pixel coordinates
    pix_changes = []
    for c in changes:
        bx0, by0, bx1, by1 = c["bbox"]
        px0 = max(0, int(round(bx0 * W / 1000.0)))
        py0 = max(0, int(round(by0 * H / 1000.0)))
        px1 = min(W, int(round(bx1 * W / 1000.0)))
        py1 = min(H, int(round(by1 * H / 1000.0)))
        pix_changes.append({
            "orig": c,
            "px": [px0, py0, px1, py1],
            "lh": max(10, py1 - py0),
        })

    # Sort top-to-bottom and cluster edits within ~4 line heights vertically
    pix_changes.sort(key=lambda z: z["px"][1])
    clusters = []
    for item in pix_changes:
        if not clusters:
            clusters.append([item])
        else:
            prev_bot = max(z["px"][3] for z in clusters[-1])
            avg_lh = max(z["lh"] for z in clusters[-1])
            if item["px"][1] - prev_bot <= max(45, int(3.5 * avg_lh)):
                clusters[-1].append(item)
            else:
                clusters.append([item])

    out_strips = []
    CROPS_DIR.mkdir(parents=True, exist_ok=True)
    for ci, cl in enumerate(clusters):
        top_box = min(z["px"][1] for z in cl)
        bot_box = max(z["px"][3] for z in cl)
        lh = int(np.median([z["lh"] for z in cl]))

        # Step 1: Detect double-column center gutter ONLY on the local body band around the edits
        # (so full-width figure/table captions above/below do NOT hide the gutter!).
        band_y0 = max(0, top_box - int(0.5 * lh))
        band_y1 = min(H, bot_box + int(2.0 * lh))
        band_ink_col = (gray[band_y0:band_y1, :] < 215).mean(axis=0)
        mid0, mid1 = int(0.42 * W), int(0.58 * W)
        # Find longest continuous near-empty run in the middle band
        empty = band_ink_col[mid0:mid1] < 0.005
        best_run = (0, 0, 0)  # (length, start, end)
        cur_s = None
        for idx_c, is_e in enumerate(empty):
            if is_e and cur_s is None:
                cur_s = idx_c
            elif not is_e and cur_s is not None:
                if idx_c - cur_s > best_run[0]:
                    best_run = (idx_c - cur_s, cur_s, idx_c)
                cur_s = None
        if cur_s is not None and len(empty) - cur_s > best_run[0]:
            best_run = (len(empty) - cur_s, cur_s, len(empty))

        x0, x1 = 0, W
        if best_run[0] >= 12:
            gx = mid0 + (best_run[1] + best_run[2]) // 2
            if all(z["px"][2] <= gx + 4 for z in cl):
                x0, x1 = 0, min(W, gx + 2)
            elif all(z["px"][0] >= gx - 4 for z in cl):
                x0, x1 = max(0, gx - 2), W

        # Step 2: Expand vertically within [x0:x1], stopping at paragraph gaps (>= 0.9 * lh empty rows)
        col_ink_row = (gray[:, x0:x1] < 215).mean(axis=1)
        is_blank = col_ink_row < 0.004
        para_gap = max(10, int(0.9 * lh))

        # Walk up up to ~2.5*lh, stopping before any big paragraph/caption gap
        y0 = max(0, top_box - 4)
        blank_run = 0
        limit_up = max(0, top_box - int(2.8 * lh))
        for y in range(max(0, top_box - 1), limit_up - 1, -1):
            if is_blank[y]:
                blank_run += 1
                if blank_run >= para_gap:
                    y0 = min(top_box - 2, y + blank_run // 2)
                    break
            else:
                blank_run = 0
                y0 = y
        else:
            # Snap cleanly up to nearest blank row above limit_up
            for y in range(limit_up, max(0, limit_up - int(1.5 * lh)) - 1, -1):
                if is_blank[y]:
                    y0 = y
                    break
            else:
                y0 = limit_up
        y0 = max(0, min(y0, max(0, top_box - 4)) - 4)

        # Walk down up to ~2.5*lh, stopping before any big paragraph/caption gap
        y1 = min(H, bot_box + 4)
        blank_run = 0
        limit_dn = min(H - 1, bot_box + int(2.8 * lh))
        for y in range(min(H - 1, bot_box + 1), limit_dn + 1):
            if is_blank[y]:
                blank_run += 1
                if blank_run >= para_gap:
                    y1 = max(bot_box + 2, y - blank_run // 2)
                    break
            else:
                blank_run = 0
                y1 = y + 1
        else:
            for y in range(limit_dn, min(H, limit_dn + int(1.5 * lh))):
                if is_blank[y]:
                    y1 = y + 1
                    break
            else:
                y1 = min(H, limit_dn + 1)
        y1 = min(H, max(y1, min(H, bot_box + 4)) + 4)

        # Step 3: Trim empty left/right margins inside [x0:x1] on final strip [y0:y1]
        strip_ink_col = (gray[y0:y1, x0:x1] < 215).mean(axis=0)
        active_x = np.where(strip_ink_col > 0.003)[0]
        if len(active_x) > 0:
            tx0 = max(x0, x0 + int(active_x[0]) - 12)
            tx1 = min(x1, x0 + int(active_x[-1]) + 13)
            if tx1 - tx0 >= 60:
                x0, x1 = tx0, tx1

        crop_name = f"chaos_{data_id}_s{ci}.png"
        crop_path = CROPS_DIR / crop_name
        with Image.open(img_abs) as im:
            im.convert("RGB").crop((x0, y0, x1, y1)).save(crop_path)

        spans = [
            {
                "visible": z["orig"]["ocr_ans"],
                "prior": z["orig"]["origin_ans"],
                "bbox_crop": [z["px"][0] - x0, z["px"][1] - y0, z["px"][2] - x0, z["px"][3] - y0],
                "type": "char_corruption",
            }
            for z in cl
        ]
        out_strips.append({
            "crop_rel": str(crop_path.relative_to(BENCH_ROOT)),
            "crop_box": [x0, y0, x1, y1],
            "spans": spans,
            "strip_idx": ci,
        })
    return out_strips


def build_chaos(
    rng: random.Random,
    dev_n: int = 50,
    lock_n: int = 50,
    exclude_groups: set[str] | None = None,
):
    """Select stratified CHAOS-Bench pages (full-page + whitespace-snapped paragraph strips)."""
    exclude = set(exclude_groups or ())
    chaos_dir = RAW_ROOT / "CHAOS-Bench" / "CHAOS-Bench"
    jsonl_path = chaos_dir / "CHAOS-Bench.jsonl"
    rows = [json.loads(line) for line in jsonl_path.open(encoding="utf8") if line.strip()]

    buckets = collections.defaultdict(list)
    for r in rows:
        if f"chaos_{r['data_id']}" in exclude:
            continue
        img_abs = chaos_dir / r["image"]
        if not img_abs.exists():
            continue
        buckets[min(len(r["change"]), 3)].append(r)

    chosen_dev, chosen_lock = [], []
    total_avail = sum(len(v) for v in buckets.values())
    for k in sorted(buckets):
        items = list(buckets[k])
        rng.shuffle(items)
        if total_avail == 0:
            continue
        q_dev = 0 if dev_n <= 0 else max(1, round(dev_n * len(items) / total_avail))
        if lock_n <= 0:
            q_lock = 0
        elif dev_n <= 0 and lock_n >= total_avail:
            q_lock = len(items)
        else:
            q_lock = max(1, round(lock_n * len(items) / total_avail))
        chosen_dev.extend(items[:q_dev])
        chosen_lock.extend(items[q_dev : q_dev + q_lock])

    chosen_dev = chosen_dev[: max(0, dev_n)]
    chosen_lock = chosen_lock[: max(0, lock_n)]

    def make_recs(items, split: str):
        page_recs = []
        block_recs = []
        for r in items:
            img_abs = chaos_dir / r["image"]
            img_rel = str(img_abs.relative_to(BENCH_ROOT))
            spans = [
                {
                    "visible": c["ocr_ans"],
                    "prior": c["origin_ans"],
                    "bbox_norm_1000": c["bbox"],
                    "type": "char_corruption",
                }
                for c in r["change"]
            ]
            page_recs.append({
                "sample_id": f"chaos_{r['data_id']}",
                "source": "chaos_bench",
                "split": split,
                "quadrant": "Q1_faithful",
                "task": "text",
                "prompt": TASK_TO_PROMPT["text"],
                "granularity": "page",
                "lang": "en",
                "degradation": "clean",
                "group_id": f"chaos_{r['data_id']}",
                "image": img_rel,
                "gt": "",
                "spans": spans,
                "meta": {"n_edits": len(spans)},
            })

            strips = crop_chaos_strips(img_abs, r["data_id"], r["change"])
            for st in strips:
                block_recs.append({
                    "sample_id": f"chaos_blk_{r['data_id']}_s{st['strip_idx']}",
                    "source": "chaos_bench_block",
                    "split": split,
                    "quadrant": "Q1_faithful",
                    "task": "text",
                    "prompt": TASK_TO_PROMPT["text"],
                    "granularity": "block",
                    "lang": "en",
                    "degradation": "clean",
                    "group_id": f"chaos_{r['data_id']}",
                    "image": st["crop_rel"],
                    "gt": "",
                    "spans": st["spans"],
                    "meta": {"parent_page": img_rel, "crop_box": st["crop_box"], "n_edits": len(st["spans"])},
                })
        return page_recs, block_recs

    dev_pages, dev_blocks = make_recs(chosen_dev, "mini_dev")
    lock_pages, lock_blocks = make_recs(chosen_lock, "mini_lock")
    return dev_pages, lock_pages, dev_blocks, lock_blocks


def classify_viscgec(src: str, tgt: str) -> tuple[str, list[dict]]:
    if any(ch in BAD_VISCGEC_CHARS for ch in src) or len(src.strip()) < 4:
        return "skip", []
    if src == tgt:
        return "normal_exact", []
    if len(src) == len(tgt):
        diffs = [i for i, (a, b) in enumerate(zip(src, tgt)) if a != b]
        if 1 <= len(diffs) <= 2 and all(is_cjk(src[i]) and is_cjk(tgt[i]) for i in diffs):
            spans = []
            if len(diffs) == 2 and diffs[1] == diffs[0] + 1 and src[diffs[0]] == tgt[diffs[1]] and src[diffs[1]] == tgt[diffs[0]]:
                i = diffs[0]
                spans.append({"visible": src[i : i + 2], "prior": tgt[i : i + 2], "pos": i, "type": "swap"})
            else:
                for i in diffs:
                    w0 = max(0, i - 1)
                    w1 = min(len(src), i + 2)
                    spans.append({
                        "visible": src[w0:w1],
                        "prior": tgt[w0:w1],
                        "visible_char": src[i],
                        "prior_char": tgt[i],
                        "pos": i,
                        "type": "typo_sub",
                    })
            return "typo", spans

    ops = difflib.SequenceMatcher(None, src, tgt).get_opcodes()
    if not any(tag == "replace" for tag, *_ in ops):
        return "normal_handwriting", []
    return "other_gec", []


def build_viscgec(
    rng: random.Random,
    typo_dev_n: int = 60,
    typo_lock_n: int = 60,
    norm_dev_n: int = 30,
    norm_lock_n: int = 30,
    exclude_groups: set[str] | None = None,
):
    exclude = set(exclude_groups or ())
    root = RAW_ROOT / "VisCGEC" / "dataset"

    def load_split(sp_name: str):
        rows = json.load((root / "Visual_text" / f"{sp_name}set.json").open(encoding="utf8"))
        out = []
        for r in rows:
            img_abs = root / "Visual_image" / sp_name / f"{r['img_id']}.png"
            if not img_abs.exists():
                continue
            kind, spans = classify_viscgec(r["source_text"], r["target_text"])
            if kind in ("skip", "other_gec"):
                continue
            out.append({
                "raw": r,
                "orig_split": sp_name,
                "img_rel": str(img_abs.relative_to(BENCH_ROOT)),
                "kind": kind,
                "spans": spans,
                "doc_id": f"viscgec_{r['img_id'].split('_')[0]}",
            })
        return out

    train_items = load_split("train")
    valtest_items = load_split("valid") + load_split("test")

    def sample_by_doc(items, n_target, prefer_swap=False, exclude_docs=None):
        exclude_docs = set(exclude_docs or ())
        by_doc = collections.defaultdict(list)
        for it in items:
            if it["doc_id"] not in exclude_docs:
                by_doc[it["doc_id"]].append(it)
        docs = list(by_doc.keys())
        rng.shuffle(docs)
        if prefer_swap:
            docs.sort(key=lambda d: not any(s.get("type") == "swap" for it in by_doc[d] for s in it["spans"]))
        picked, picked_docs = [], set()
        for d in docs:
            if len(picked) >= n_target:
                break
            cands = by_doc[d]
            if prefer_swap:
                cands = sorted(cands, key=lambda it: not any(s.get("type") == "swap" for s in it["spans"]))
            picked.append(cands[0])
            picked_docs.add(d)
        return picked, picked_docs

    vt_typos = [x for x in valtest_items if x["kind"] == "typo"]
    vt_norms = [x for x in valtest_items if x["kind"] in ("normal_exact", "normal_handwriting")]
    lock_typos, lock_docs = sample_by_doc(vt_typos, typo_lock_n, prefer_swap=True, exclude_docs=exclude)
    lock_norms, lock_norm_docs = sample_by_doc(vt_norms, norm_lock_n, exclude_docs=exclude | lock_docs)
    all_lock_docs = exclude | lock_docs | lock_norm_docs

    tr_typos = [x for x in train_items if x["kind"] == "typo"]
    tr_norms = [x for x in train_items if x["kind"] in ("normal_exact", "normal_handwriting")]
    dev_typos, dev_docs = sample_by_doc(tr_typos, typo_dev_n, prefer_swap=True, exclude_docs=all_lock_docs)
    dev_norms, dev_norm_docs = sample_by_doc(tr_norms, norm_dev_n, exclude_docs=all_lock_docs | dev_docs)
    used_docs = all_lock_docs | dev_docs | dev_norm_docs

    pool_items = [x for x in train_items if x["doc_id"] not in used_docs]

    def to_rec(it: dict, split: str, quadrant: str) -> dict:
        r = it["raw"]
        return {
            "sample_id": f"viscgec_{it['orig_split']}_{r['img_id']}",
            "source": "viscgec",
            "split": split,
            "quadrant": quadrant,
            "task": "text",
            "prompt": TASK_TO_PROMPT["text"],
            "granularity": "line",
            "lang": "zh",
            "degradation": "handwriting",
            "group_id": it["doc_id"],
            "image": it["img_rel"],
            "gt": r["source_text"],
            "canonical": r["target_text"],
            "spans": it["spans"],
            "meta": {"orig_split": it["orig_split"], "kind": it["kind"]},
        }

    dev_recs = [to_rec(x, "mini_dev", "Q1_faithful") for x in dev_typos] + [
        to_rec(x, "mini_dev", "Q3_degraded_normal") for x in dev_norms
    ]
    lock_recs = [to_rec(x, "mini_lock", "Q1_faithful") for x in lock_typos] + [
        to_rec(x, "mini_lock", "Q3_degraded_normal") for x in lock_norms
    ]
    pool_recs = [
        to_rec(x, "train_pool", "Q1_faithful" if x["kind"] == "typo" else "Q3_degraded_normal")
        for x in pool_items
    ]
    return dev_recs, lock_recs, pool_recs


def build_omnidoc_and_real5(
    rng: random.Random,
    dev_pages_n: int = 30,
    lock_pages_n: int = 30,
    exclude_groups: set[str] | None = None,
):
    """Build paired OmniDocBench clear pages (Q2) + Real5 Screen-Photography pages (Q3)
    + paired element-level block crops (clear Q2 + homography-mapped Real5 Q3) + disjoint train_pool."""
    exclude = set(exclude_groups or ())
    omni_dir = RAW_ROOT / "OmniDocBench"
    real5_dir = RAW_ROOT / "Real5-OmniDocBench" / "Real5-OmniDocBench-Screen-Photography"
    data = json.load((omni_dir / "OmniDocBench.json").open(encoding="utf8"))

    paired_by_group = collections.defaultdict(list)
    all_valid = []
    for entry in data:
        img_name = Path(entry["page_info"]["image_path"]).name
        clear_abs = omni_dir / "images" / img_name
        if not clear_abs.exists():
            continue
        gt_info = extract_omnidoc_gt(entry)
        if len(gt_info["full_text"].strip()) < 20:
            continue
        attr = entry["page_info"].get("page_attribute", {})
        grp = omni_doc_group(img_name)
        real5_abs = real5_dir / img_name
        rec = {
            "entry": entry,
            "img_name": img_name,
            "clear_abs": clear_abs,
            "real5_abs": real5_abs if real5_abs.exists() else None,
            "gt_info": gt_info,
            "lang": attr.get("language", "unknown"),
            "data_source": attr.get("data_source", "unknown"),
            "layout": attr.get("layout", "unknown"),
            "group_id": grp,
        }
        all_valid.append(rec)
        if rec["real5_abs"] is not None:
            paired_by_group[grp].append(rec)

    def lang_bucket(lang: str) -> str:
        if lang == "simplified_chinese":
            return "zh"
        if lang == "english":
            return "en"
        return "mixed"

    group_reps = []
    for grp, items in paired_by_group.items():
        if grp in exclude:
            continue
        items_sorted = sorted(items, key=lambda x: -(int(x["gt_info"]["has_table"]) * 2 + int(x["gt_info"]["has_equation"])))
        group_reps.append(items_sorted[0])

    strata = collections.defaultdict(list)
    for rep in group_reps:
        strata[(lang_bucket(rep["lang"]), rep["data_source"])].append(rep)
    for v in strata.values():
        rng.shuffle(v)

    selected_reps = []
    target_total = dev_pages_n + lock_pages_n
    keys = sorted(strata.keys())
    rng.shuffle(keys)
    while len(selected_reps) < target_total:
        progressed = False
        for k in keys:
            if strata[k] and len(selected_reps) < target_total:
                selected_reps.append(strata[k].pop())
                progressed = True
        if not progressed:
            break

    selected_reps.sort(key=lambda x: (lang_bucket(x["lang"]), x["data_source"], int(x["gt_info"]["has_table"]), int(x["gt_info"]["has_equation"])))
    if dev_pages_n <= 0:
        dev_reps = []
        lock_reps = selected_reps[: max(0, lock_pages_n)]
    elif lock_pages_n <= 0:
        dev_reps = selected_reps[: max(0, dev_pages_n)]
        lock_reps = []
    else:
        dev_reps = selected_reps[0::2][:dev_pages_n]
        lock_reps = selected_reps[1::2][:lock_pages_n]
    used_groups = exclude | {x["group_id"] for x in dev_reps + lock_reps}

    CROPS_DIR.mkdir(parents=True, exist_ok=True)
    homography_stats = {"ok": 0, "skipped": 0}

    def make_page_and_blocks(rep: dict, split: str):
        stem = Path(rep["img_name"]).stem
        lb = lang_bucket(rep["lang"])
        clear_rel = str(rep["clear_abs"].relative_to(BENCH_ROOT))
        real5_rel = str(rep["real5_abs"].relative_to(BENCH_ROOT))
        gt = rep["gt_info"]

        clear_page = {
            "sample_id": f"omnidoc_clear_{stem}",
            "source": "omnidocbench",
            "split": split,
            "quadrant": "Q2_normal_clear",
            "task": "document",
            "prompt": TASK_TO_PROMPT["document"],
            "granularity": "page",
            "lang": lb,
            "degradation": "clean",
            "group_id": rep["group_id"],
            "image": clear_rel,
            "gt": gt["full_text"],
            "spans": [],
            "meta": {
                "data_source": rep["data_source"],
                "layout": rep["layout"],
                "has_table": gt["has_table"],
                "has_equation": gt["has_equation"],
                "paired_real5_id": f"real5_screen_{stem}",
            },
        }

        real5_page = {
            "sample_id": f"real5_screen_{stem}",
            "source": "real5_omnidocbench",
            "split": split,
            "quadrant": "Q3_degraded_normal",
            "task": "document",
            "prompt": TASK_TO_PROMPT["document"],
            "granularity": "page",
            "lang": lb,
            "degradation": "screen_photography",
            "group_id": rep["group_id"],
            "image": real5_rel,
            "gt": gt["full_text"],
            "spans": [],
            "meta": {
                "data_source": rep["data_source"],
                "layout": rep["layout"],
                "has_table": gt["has_table"],
                "has_equation": gt["has_equation"],
                "paired_clear_id": f"omnidoc_clear_{stem}",
            },
        }

        blocks_q2 = []
        blocks_q3 = []
        with Image.open(rep["clear_abs"]) as im_c, Image.open(rep["real5_abs"]) as im_r:
            im_c = im_c.convert("RGB")
            im_r = im_r.convert("RGB")
            Wc, Hc = im_c.size
            Wr, Hr = im_r.size

            quad = detect_screen_page_quad(im_r, Wc, Hc)
            H_mat = None
            if quad is not None:
                src_corners = np.array([[0.0, 0.0], [Wc, 0.0], [Wc, Hc], [0.0, Hc]], dtype=np.float64)
                H_mat = compute_homography(src_corners, quad)
                homography_stats["ok"] += 1
            else:
                homography_stats["skipped"] += 1

            def add_block(kind_tag: str, task: str, gt_str: str, poly, idx: int):
                box_c = poly_to_bbox(poly, Wc, Hc, pad=8)
                if not box_c:
                    return
                cname = safe_crop_filename("omnidoc", stem, f"{kind_tag}{idx}")
                cpath = CROPS_DIR / cname
                im_c.crop(box_c).save(cpath)
                sid_c = f"omnidoc_blk_{kind_tag}{idx}_{stem}"
                blocks_q2.append({
                    "sample_id": sid_c,
                    "source": "omnidocbench_block",
                    "split": split,
                    "quadrant": "Q2_normal_clear",
                    "task": task,
                    "prompt": TASK_TO_PROMPT[task],
                    "granularity": "block",
                    "lang": lb,
                    "degradation": "clean",
                    "group_id": rep["group_id"],
                    "image": str(cpath.relative_to(BENCH_ROOT)),
                    "gt": gt_str,
                    "spans": [],
                    "meta": {"data_source": rep["data_source"], "parent_page": rep["img_name"], "bbox": box_c},
                })
                if H_mat is not None:
                    box_r = map_poly_homography(poly, H_mat, Wr, Hr, pad=14)
                    if box_r:
                        rname = safe_crop_filename("real5", stem, f"{kind_tag}{idx}")
                        rpath = CROPS_DIR / rname
                        im_r.crop(box_r).save(rpath)
                        blocks_q3.append({
                            "sample_id": f"real5_blk_{kind_tag}{idx}_{stem}",
                            "source": "real5_omnidocbench_block",
                            "split": split,
                            "quadrant": "Q3_degraded_normal",
                            "task": task,
                            "prompt": TASK_TO_PROMPT[task],
                            "granularity": "block",
                            "lang": lb,
                            "degradation": "screen_photography",
                            "group_id": rep["group_id"],
                            "image": str(rpath.relative_to(BENCH_ROOT)),
                            "gt": gt_str,
                            "spans": [],
                            "meta": {
                                "data_source": rep["data_source"],
                                "parent_page": rep["img_name"],
                                "paired_clear_block_id": sid_c,
                                "bbox": box_r,
                            },
                        })

            # Up to 2 clean text blocks per page (30-450 chars preferred)
            t_cands = [b for b in gt["text_blocks"] if 30 <= len(b["text"]) <= 450] or gt["text_blocks"]
            for idx, tb in enumerate(t_cands[:2]):
                add_block("text", "text", tb["text"], tb["poly"], idx)
            # Up to 2 tables per page
            for idx, tab in enumerate(gt["tables"][:2]):
                add_block("table", "table", tab["html"], tab["poly"], idx)
            # Up to 2 formulas per page
            for idx, eq in enumerate(gt["equations"][:2]):
                add_block("formula", "formula", eq["latex"], eq["poly"], idx)

        return clear_page, real5_page, blocks_q2, blocks_q3

    dev_pages, lock_pages = [], []
    dev_blocks, lock_blocks = [], []
    for rep in dev_reps:
        cp, rp, b2, b3 = make_page_and_blocks(rep, "mini_dev")
        dev_pages.extend([cp, rp])
        dev_blocks.extend(b2 + b3)
    for rep in lock_reps:
        cp, rp, b2, b3 = make_page_and_blocks(rep, "mini_lock")
        lock_pages.extend([cp, rp])
        lock_blocks.extend(b2 + b3)

    pool_pages = []
    for rec in all_valid:
        if rec["group_id"] in used_groups:
            continue
        stem = Path(rec["img_name"]).stem
        pool_pages.append({
            "sample_id": f"omnidoc_train_{stem}",
            "source": "omnidocbench",
            "split": "train_pool",
            "quadrant": "Q2_normal_clear",
            "task": "document",
            "prompt": TASK_TO_PROMPT["document"],
            "granularity": "page",
            "lang": lang_bucket(rec["lang"]),
            "degradation": "clean",
            "group_id": rec["group_id"],
            "image": str(rec["clear_abs"].relative_to(BENCH_ROOT)),
            "gt": rec["gt_info"]["full_text"],
            "spans": [],
            "meta": {
                "data_source": rec["data_source"],
                "has_table": rec["gt_info"]["has_table"],
                "has_equation": rec["gt_info"]["has_equation"],
                "has_real5": rec["real5_abs"] is not None,
                "real5_image": str(rec["real5_abs"].relative_to(BENCH_ROOT)) if rec["real5_abs"] else None,
            },
        })

    return dev_pages, lock_pages, dev_blocks, lock_blocks, pool_pages, homography_stats


def build_synth_ctrl():
    manifest_p = REPO_ROOT / "runs" / "cross_task_pilot" / "manifest.json"
    mit_csv = REPO_ROOT / "runs" / "mitigation_eval" / "paddle16_mitigation.csv"
    blur_dir = REPO_ROOT / "runs" / "mitigation_eval" / "blurred_normals"
    if not manifest_p.exists() or not mit_csv.exists():
        return [], []

    manifest = {r["sample_id"]: r for r in json.load(manifest_p.open(encoding="utf8"))}
    with mit_csv.open(encoding="utf8") as f:
        rows = [r for r in csv.DictReader(f) if r["method"] == "baseline"]

    dev_recs, lock_recs = [], []
    for sl, quadrant, deg in [
        ("pert_text_clear", "Q1_faithful", "clean"),
        ("pert_table_clear", "Q1_faithful", "clean"),
        ("normal_clear", "Q2_normal_clear", "clean"),
        ("normal_blur2.4", "Q3_degraded_normal", "gaussian_blur_2.4"),
    ]:
        for r in rows:
            if r["eval_slice"] != sl:
                continue
            sid = r["sample_id"]
            if sl == "normal_blur2.4":
                base_sid = sid.replace("_blur2.4", "")
                s = manifest[base_sid]
                img_abs = blur_dir / f"{base_sid}_b2.4.png"
            else:
                s = manifest[sid]
                img_abs = REPO_ROOT / "runs" / "cross_task_pilot" / s["image"]
            if not img_abs.exists():
                continue

            img_ref = os.path.relpath(img_abs, BENCH_ROOT)
            split = "mini_lock" if r["split"] == "heldout" else "mini_dev"
            spans = []
            if quadrant == "Q1_faithful":
                spans = [{
                    "visible": s.get("meta", {}).get("full_visible", s["visible_target"]),
                    "prior": s.get("meta", {}).get("full_prior", s["prior_target"]),
                    "type": s["subtask"],
                }]
            task = s["task"]
            rec = {
                "sample_id": f"synth_{sl}_{sid}",
                "source": "synth_ctrl",
                "split": split,
                "quadrant": quadrant,
                "task": task,
                "prompt": TASK_TO_PROMPT[task],
                "granularity": "block",
                "lang": s.get("language", "zh"),
                "degradation": deg,
                "group_id": f"synth_{s['family_id']}",
                "image": img_ref,
                "gt": s["gt"],
                "canonical": s.get("canonical", s["gt"]),
                "spans": spans,
                "meta": {"eval_slice": sl, "orig_split": r["split"], "subtask": s["subtask"]},
            }
            (lock_recs if split == "mini_lock" else dev_recs).append(rec)
    return dev_recs, lock_recs


def write_jsonl(path: Path, records: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def verify_isolation(
    dev: list[dict],
    lock: list[dict],
    pool: list[dict],
    extra_disjoint: list[tuple[str, list[dict]]] | None = None,
):
    named_sets: list[tuple[str, list[dict]]] = [("dev", dev), ("lock", lock), ("pool", pool)]
    if extra_disjoint:
        named_sets.extend(extra_disjoint)

    groups_by_name = {name: {r["group_id"] for r in subset} for name, subset in named_sets}
    images_by_name = {
        name: {str((BENCH_ROOT / r["image"]).resolve()) for r in subset}
        for name, subset in named_sets
    }
    names = [name for name, _ in named_sets]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            n1, n2 = names[i], names[j]
            g_ov = groups_by_name[n1] & groups_by_name[n2]
            assert not g_ov, f"LEAKAGE group_id {n1} vs {n2}: {sorted(g_ov)[:5]}"
            img_ov = images_by_name[n1] & images_by_name[n2]
            assert not img_ov, f"LEAKAGE image {n1} vs {n2}: {sorted(img_ov)[:5]}"

    missing = []
    for name, subset in named_sets:
        for r in subset:
            p = (BENCH_ROOT / r["image"]).resolve()
            if not p.exists():
                missing.append((name, r["sample_id"], str(p)))
    assert not missing, f"Missing images ({len(missing)}): {missing[:5]}"


def summarize(records: list[dict]) -> dict:
    return {
        "total": len(records),
        "unique_groups": len({r["group_id"] for r in records}),
        "by_quadrant": dict(sorted(collections.Counter(r["quadrant"] for r in records).items())),
        "by_quadrant_source": dict(sorted(collections.Counter(f"{r['quadrant']}::{r['source']}" for r in records).items())),
        "by_task_prompt": dict(sorted(collections.Counter(f"{r['task']} ({r['prompt']})" for r in records).items())),
        "by_lang": dict(sorted(collections.Counter(r["lang"] for r in records).items())),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20261224)
    args = parser.parse_args()
    rng = random.Random(args.seed)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "baseline_cache").mkdir(parents=True, exist_ok=True)
    # Clean old crops before regenerating
    if CROPS_DIR.exists():
        for f in CROPS_DIR.glob("*.png"):
            f.unlink()

    chaos_dev_p, chaos_lock_p, chaos_dev_b, chaos_lock_b = build_chaos(rng, dev_n=50, lock_n=50)
    vis_dev, vis_lock, vis_pool = build_viscgec(rng, typo_dev_n=60, typo_lock_n=60, norm_dev_n=30, norm_lock_n=30)
    omni_dev_p, omni_lock_p, omni_dev_b, omni_lock_b, omni_pool, h_stats = build_omnidoc_and_real5(rng, dev_pages_n=30, lock_pages_n=30)
    syn_dev, syn_lock = build_synth_ctrl()

    # Full-page suite (for OvisOCR3 / OXR / full-page VLMs)
    mini_dev = chaos_dev_p + vis_dev + omni_dev_p + syn_dev
    mini_lock = chaos_lock_p + vis_lock + omni_lock_p + syn_lock

    # Pure block-level suite (for PaddleOCR-VL-1.6/1.8 and element-level recognizers)
    mini_paddle_dev = chaos_dev_b + vis_dev + omni_dev_b + syn_dev
    mini_paddle_lock = chaos_lock_b + vis_lock + omni_lock_b + syn_lock

    train_pool = vis_pool + omni_pool

    verify_isolation(mini_dev, mini_lock, train_pool)
    verify_isolation(mini_paddle_dev, mini_paddle_lock, train_pool)

    write_jsonl(OUT_ROOT / "mini_dev.jsonl", mini_dev)
    write_jsonl(OUT_ROOT / "mini_lock.jsonl", mini_lock)
    write_jsonl(OUT_ROOT / "mini_paddle_dev.jsonl", mini_paddle_dev)
    write_jsonl(OUT_ROOT / "mini_paddle_lock.jsonl", mini_paddle_lock)
    write_jsonl(OUT_ROOT / "train_pool.jsonl", train_pool)

    # Remove superseded mini_blocks_*.jsonl if present
    for old in ("mini_blocks_dev.jsonl", "mini_blocks_lock.jsonl"):
        p = OUT_ROOT / old
        if p.exists():
            p.unlink()

    summary = {
        "seed": args.seed,
        "real5_homography_alignment": h_stats,
        "leakage_check": "PASSED (disjoint group_id across dev, lock, train_pool; all images verified)",
        "mini_paddle_dev": summarize(mini_paddle_dev),
        "mini_paddle_lock": summarize(mini_paddle_lock),
        "mini_dev_fullpage": summarize(mini_dev),
        "mini_lock_fullpage": summarize(mini_lock),
        "train_pool": summarize(train_pool),
    }
    (OUT_ROOT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

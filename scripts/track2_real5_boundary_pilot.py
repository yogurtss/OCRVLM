#!/usr/bin/env python3
"""Track 2 (Real5 Real-Bottleneck Pilot): Page-Contextual Invariance Self-Distillation (PC-ISD).

Addresses PaddleOCR-VL-1.8's #1 empirically audited bottleneck on Real5-OmniDocBench:
  - Loose/shifted real-world crop boundaries leaking adjacent captions, footnotes, headers,
    or clipped neighbor lines into table/formula/text crops, compounded by screen-photo
    perspective warp, glare, moire, blur, and JPEG artifacts.

Key properties:
  - 100% strictly disjoint training pages from OmniDocBench full pages (zero doc-prefix
    overlap with full_paddle_eval.jsonl, mini_paddle_dev.jsonl, or mini_paddle_lock.jsonl).
  - Native-dialect Self-Distillation: extracts frozen PaddleOCR-VL-1.8's own tight-crop
    predictions y_tight (preserving native OTSL tables and \\[...\\] formulas!), quality-
    filtered against clean OmniDocBench GT so teacher errors are never distilled.
  - Cross-view aligned loss:
      * Perturbed view I_pert (real adjacent caption/neighbor intrusion + screen-photo warp):
          CE(y_tight | I_pert) + 0.5 * KL(p_ref(. | I_tight) || p_theta(. | I_pert))
      * Clean anchor view I_tight:
          0.2 * CE(y_tight | I_tight) + 1.0 * KL(p_ref(. | I_tight) || p_theta(. | I_tight))
  - Strictly 1.00x native greedy inference after merge_and_unload(), evaluated on the EXACT
    same untouched held-out suites as Route 1 (baseline_eval.json).
"""

from __future__ import annotations

from argparse import ArgumentParser
import gc
import io
import json
import math
from pathlib import Path
import random
import re
import sys
import time

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import torch
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText, AutoProcessor, get_cosine_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_repeated_spelling as repeated
import probe_spelling_history as hist_probe
import step2_targeted_lora_pilot as s2
from ocr_mech.config import digest
from ocr_mech.metrics.table_teds import compute_teds

TASK_TO_PROMPT = {
    "text": "OCR:",
    "formula": "Formula Recognition:",
    "table": "Table Recognition:",
}


# ---------------------------------------------------------------------------
# 1. Strict Split-Disjoint Full-Page Loader
# ---------------------------------------------------------------------------

def _doc_prefix(stem: str) -> str:
    s = re.sub(r"\.pdf_\d+$", "", stem)
    s = re.sub(r"_page_\d+$", "", s)
    return s


def collect_forbidden_eval_pages(bench_root: Path) -> tuple[set[str], set[str]]:
    eval_stems: set[str] = set()
    for rel in (
        "full_suite/full_paddle_eval.jsonl",
        "public_mini/mini_paddle_dev.jsonl",
        "public_mini/mini_paddle_lock.jsonl",
    ):
        p = bench_root / rel
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            gid = r.get("group_id", "")
            if gid:
                eval_stems.add(re.sub(r"^(omnidoc_|real5_)", "", gid))
            img = r.get("image", "")
            if img:
                name = Path(img).name
                m = re.match(r"^(?:omnidoc_|real5_)?(.+?)_(?:text|formula|table)\d+\.", name)
                if m:
                    eval_stems.add(m.group(1))
    eval_prefixes = {_doc_prefix(s) for s in eval_stems if s}
    return eval_stems, eval_prefixes


def _poly_to_box(poly: list[float], W: int, H: int) -> tuple[int, int, int, int] | None:
    if not poly or len(poly) < 8:
        return None
    xs = poly[0::2]
    ys = poly[1::2]
    x1 = max(0, min(W - 1, int(math.floor(min(xs)))))
    y1 = max(0, min(H - 1, int(math.floor(min(ys)))))
    x2 = max(0, min(W, int(math.ceil(max(xs)))))
    y2 = max(0, min(H, int(math.ceil(max(ys)))))
    if x2 - x1 < 16 or y2 - y1 < 12:
        return None
    return (x1, y1, x2, y2)


def _pad_box(box: tuple[int, int, int, int], W: int, H: int, pad: int = 6) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    return (max(0, x1 - pad), max(0, y1 - pad), min(W, x2 + pad), min(H, y2 + pad))


def collect_disjoint_blocks(
    bench_root: Path,
    max_tables: int = 120,
    max_formulas: int = 150,
    max_texts: int = 180,
    seed: int = 20261228,
) -> list[dict]:
    rng = random.Random(seed + 202)
    raw_root = bench_root / "raw/OmniDocBench"
    img_dir = raw_root / "images"
    disk_imgs = {p.name for p in img_dir.iterdir()}
    pages = json.loads((raw_root / "OmniDocBench.json").read_text(encoding="utf-8"))
    eval_stems, eval_prefixes = collect_forbidden_eval_pages(bench_root)

    buckets: dict[str, list[dict]] = {"table": [], "formula": [], "text": []}
    n_train_pages = 0

    for p in pages:
        img_name = p["page_info"]["image_path"]
        if img_name not in disk_imgs:
            continue
        st = Path(img_name).stem
        dp = _doc_prefix(st)
        if st in eval_stems or dp in eval_prefixes or any(es in st or st in es for es in eval_stems if len(es) >= 8):
            continue
        n_train_pages += 1

        img_path = str((img_dir / img_name).resolve())
        W = int(p["page_info"]["width"])
        H = int(p["page_info"]["height"])
        dets = [d for d in p.get("layout_dets", []) if not d.get("ignore")]

        # Precompute all layout boxes on this page so loose crops can intentionally swallow
        # REAL adjacent captions, footnotes, headers, or neighbor lines!
        all_boxes = []
        for d in dets:
            b = _poly_to_box(d.get("poly") or [], W, H)
            if b is not None:
                all_boxes.append((d.get("category_type", ""), b))

        for d in dets:
            cat = d.get("category_type")
            box = _poly_to_box(d.get("poly") or [], W, H)
            if box is None:
                continue
            x1, y1, x2, y2 = box

            # Find nearby vertical neighbors overlapping horizontally
            neighbors_above = []
            neighbors_below = []
            for ncat, nb in all_boxes:
                if nb == box:
                    continue
                nx1, ny1, nx2, ny2 = nb
                horiz_ov = min(x2, nx2) - max(x1, nx1)
                if horiz_ov <= 0.15 * min(x2 - x1, nx2 - nx1):
                    continue
                if 0 <= y1 - ny2 <= 260:
                    neighbors_above.append((y1 - ny2, ncat, list(nb)))
                elif 0 <= ny1 - y2 <= 260:
                    neighbors_below.append((ny1 - y2, ncat, list(nb)))
            neighbors_above.sort(key=lambda t: t[0])
            neighbors_below.sort(key=lambda t: t[0])

            rec_base = dict(
                page_image=img_path,
                page_name=img_name,
                page_w=W,
                page_h=H,
                box=list(box),
                above=neighbors_above[:2],
                below=neighbors_below[:2],
            )
            if cat == "table" and d.get("html"):
                buckets["table"].append({**rec_base, "task": "table", "gt": d["html"], "prompt": TASK_TO_PROMPT["table"]})
            elif cat == "equation_isolated" and d.get("latex"):
                lx = str(d["latex"]).strip()
                if 8 <= len(lx) <= 320:
                    buckets["formula"].append({**rec_base, "task": "formula", "gt": lx, "prompt": TASK_TO_PROMPT["formula"]})
            elif cat == "text_block" and d.get("text"):
                tx = str(d["text"]).strip()
                if 45 <= len(tx) <= 420:
                    buckets["text"].append({**rec_base, "task": "text", "gt": tx, "prompt": TASK_TO_PROMPT["text"]})

    # Prefer tables/formulas that actually have nearby captions/neighbors!
    def select_diverse(items: list[dict], limit: int) -> list[dict]:
        rng.shuffle(items)
        with_nb = [x for x in items if x["above"] or x["below"]]
        without_nb = [x for x in items if not (x["above"] or x["below"])]
        ordered = with_nb + without_nb
        # Cap per-page dominance so training covers as many pages as possible
        chosen, per_page = [], {}
        for x in ordered:
            pn = x["page_name"]
            cap = 2 if x["task"] != "table" else 3
            if per_page.get(pn, 0) >= cap:
                continue
            chosen.append(x)
            per_page[pn] = per_page.get(pn, 0) + 1
            if len(chosen) >= limit:
                break
        return chosen

    selected = (
        select_diverse(buckets["table"], max_tables)
        + select_diverse(buckets["formula"], max_formulas)
        + select_diverse(buckets["text"], max_texts)
    )
    print(
        f"Disjoint OmniDocBench pages={n_train_pages} | candidates: "
        f"table={len(buckets['table'])}, formula={len(buckets['formula'])}, text={len(buckets['text'])} | "
        f"selected={len(selected)}",
        flush=True,
    )
    return selected


# ---------------------------------------------------------------------------
# 2. Native-Dialect Teacher Cache Extraction (y_tight from Frozen Base Model)
# ---------------------------------------------------------------------------

@torch.inference_mode()
def build_or_load_teacher_cache(
    base_path: str,
    candidates: list[dict],
    cache_path: Path,
    device: str = "cuda:0",
) -> list[dict]:
    if cache_path.exists():
        rows = [json.loads(l) for l in cache_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        print(f"Loaded existing teacher cache ({len(rows)} verified items) from {cache_path}", flush=True)
        return rows

    t0 = time.time()
    processor = AutoProcessor.from_pretrained(base_path, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        base_path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device).eval()
    size_cfg = dict(processor.image_processor.size, longest_edge=1003520)

    verified = []
    kept_counts = {"table": 0, "formula": 0, "text": 0}
    seen_counts = {"table": 0, "formula": 0, "text": 0}

    for i, rec in enumerate(candidates, 1):
        task = rec["task"]
        seen_counts[task] += 1
        with Image.open(rec["page_image"]) as page_im:
            page_rgb = page_im.convert("RGB")
            W, H = page_rgb.size
            # Scale box if page_info width/height differs slightly from actual disk image size
            sx = W / max(rec["page_w"], 1)
            sy = H / max(rec["page_h"], 1)
            bx = (
                int(round(rec["box"][0] * sx)),
                int(round(rec["box"][1] * sy)),
                int(round(rec["box"][2] * sx)),
                int(round(rec["box"][3] * sy)),
            )
            tight_box = _pad_box(bx, W, H, pad=6)
            crop = page_rgb.crop(tight_box)

        lim = {"text": 512, "formula": 384, "table": 1400}[task]
        y_tight = s2.generate_one(model, processor, crop, rec["prompt"], lim, device, size_cfg).strip()
        if not y_tight or len(y_tight) > 2200:
            continue

        # Quality filter against OmniDocBench GT so we never distill teacher errors
        ok = False
        q_score = 0.0
        if task == "table":
            td, _ = compute_teds(y_tight, rec["gt"])
            q_score = round(float(td), 4)
            ok = td >= 0.88
        elif task == "formula":
            ed = s2.edit_ratio(s2.norm_formula_eval(rec["gt"]), s2.norm_formula_eval(y_tight))
            q_score = round(float(1.0 - ed), 4)
            ok = ed <= 0.14
        elif task == "text":
            ed = s2.edit_ratio(s2.norm_text_eval(rec["gt"]), s2.norm_text_eval(y_tight))
            q_score = round(float(1.0 - ed), 4)
            ok = ed <= 0.08

        if ok:
            kept_counts[task] += 1
            verified.append({
                **rec,
                "scaled_box": list(bx),
                "img_w": W,
                "img_h": H,
                "teacher_y": y_tight,
                "teacher_quality": q_score,
            })

        if i % 50 == 0 or i == len(candidates):
            print(
                f"  [teacher_cache] {i}/{len(candidates)} ({time.time()-t0:.1f}s) | kept={kept_counts}",
                flush=True,
            )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w", encoding="utf-8") as f:
        for row in verified:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Saved {len(verified)} verified native teacher items ({kept_counts}) in {time.time()-t0:.1f}s", flush=True)

    del model, processor
    gc.collect()
    torch.cuda.empty_cache()
    return verified


# ---------------------------------------------------------------------------
# 3. Page-Contextual Boundary-Intrusion & Screen-Photo Perturbation Engine
# ---------------------------------------------------------------------------

def _find_perspective_coeffs(src_pts, dst_pts):
    """Solve PIL Image.Transform.PERSPECTIVE 8 coefficients mapping dst -> src."""
    matrix = []
    for (x, y), (u, v) in zip(dst_pts, src_pts):
        matrix.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        matrix.append([0, 0, 0, x, y, 1, -v * x, -v * y])
    A = np.array(matrix, dtype=np.float64)
    B = np.array([c for pt in src_pts for c in pt], dtype=np.float64)
    res = np.linalg.lstsq(A, B, rcond=None)[0]
    return res.tolist()


def apply_screen_photo_degradation(img: Image.Image, rng: random.Random) -> Image.Image:
    """Realistic Real5 screen-photography perturbations: perspective, glare, moire, blur, JPEG."""
    w, h = img.size
    out = img

    # 1. Mild perspective warp OR slight rotation (matches real camera angle / homography residual)
    r_geo = rng.random()
    if r_geo < 0.45 and w >= 40 and h >= 24:
        dx = max(2.0, min(18.0, w * rng.uniform(0.008, 0.028)))
        dy = max(2.0, min(16.0, h * rng.uniform(0.010, 0.032)))
        src = [(0, 0), (w, 0), (w, h), (0, h)]
        dst = [
            (rng.uniform(-dx, dx), rng.uniform(-dy, dy)),
            (w + rng.uniform(-dx, dx), rng.uniform(-dy, dy)),
            (w + rng.uniform(-dx, dx), h + rng.uniform(-dy, dy)),
            (rng.uniform(-dx, dx), h + rng.uniform(-dy, dy)),
        ]
        coeffs = _find_perspective_coeffs(src, dst)
        out = out.transform((w, h), Image.Transform.PERSPECTIVE, coeffs, resample=Image.Resampling.BICUBIC)
    elif r_geo < 0.72:
        angle = rng.uniform(-2.2, 2.2)
        bg = tuple(int(np.median(np.array(out)[0, :, c])) for c in range(3))
        out = out.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=bg)

    # 2. Screen color cast / uneven lighting gradient / subtle moire banding
    arr = np.asarray(out, dtype=np.float32)
    if rng.random() < 0.75:
        # Subtle RGB white-balance shift (cool blue / warm monitor cast)
        gains = np.array(
            [rng.uniform(0.91, 1.07), rng.uniform(0.93, 1.05), rng.uniform(0.92, 1.10)],
            dtype=np.float32,
        )
        arr = arr * gains[None, None, :]

    if rng.random() < 0.55:
        # Smooth uneven illumination / glare gradient
        gx = np.linspace(rng.uniform(0.86, 1.02), rng.uniform(0.94, 1.10), arr.shape[1], dtype=np.float32)
        gy = np.linspace(rng.uniform(0.88, 1.03), rng.uniform(0.92, 1.08), arr.shape[0], dtype=np.float32)
        grad = np.outer(gy, gx)[:, :, None]
        arr = arr * grad

    if rng.random() < 0.35:
        # Subtle screen moire / pixel-grid interference
        yy, xx = np.mgrid[0 : arr.shape[0], 0 : arr.shape[1]].astype(np.float32)
        freq = rng.uniform(0.35, 1.1)
        theta = rng.uniform(0.0, math.pi)
        amp = rng.uniform(3.0, 9.0)
        wave = amp * np.sin(freq * (xx * math.cos(theta) + yy * math.sin(theta)))
        arr = arr + wave[:, :, None]

    arr = np.clip(arr, 0, 255).astype(np.uint8)
    out = Image.fromarray(arr, mode="RGB")

    # 3. Contrast/brightness jitter
    if rng.random() < 0.60:
        out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.78, 1.15))
        out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.88, 1.10))

    # 4. Downscale-upscale + mild camera defocus blur
    if rng.random() < 0.65:
        scale = rng.uniform(0.68, 0.93)
        nw, nh = max(24, int(w * scale)), max(16, int(h * scale))
        out = out.resize((nw, nh), Image.Resampling.BILINEAR).resize((w, h), Image.Resampling.BICUBIC)
    if rng.random() < 0.55:
        out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.30, 0.90)))

    # 5. JPEG compression artifacts
    if rng.random() < 0.85:
        buf = io.BytesIO()
        out.save(buf, format="JPEG", quality=rng.randint(52, 86))
        buf.seek(0)
        out = Image.open(buf).convert("RGB")
    return out


def make_page_contextual_crops(rec: dict, mode: str, rng: random.Random) -> tuple[Image.Image, Image.Image]:
    """Return (I_tight, I_pert) cut from the same real full-page document."""
    with Image.open(rec["page_image"]) as page_im:
        page_rgb = page_im.convert("RGB")
        W, H = page_rgb.size
        x1, y1, x2, y2 = rec["scaled_box"]
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)

        tight_box = _pad_box((x1, y1, x2, y2), W, H, pad=6)
        im_tight = page_rgb.crop(tight_box)
        if mode == "clean_anchor":
            return im_tight, im_tight

        sx = W / max(rec["page_w"], 1)
        sy = H / max(rec["page_h"], 1)
        task = rec["task"]

        # Start from tight box, then synthesize REAL page-contextual boundary intrusion!
        px1, py1, px2, py2 = x1, y1, x2, y2

        if task == "table":
            # Intentionally swallow real adjacent caption / footnote / neighbor text into the table crop!
            used_nb = False
            if rec["above"] and rng.random() < 0.72:
                _, _, nb = rec["above"][0]
                ny1, ny2 = int(round(nb[1] * sy)), int(round(nb[3] * sy))
                frac = rng.uniform(0.45, 1.05)
                py1 = max(0, min(py1, int(ny2 - frac * max(12, ny2 - ny1)) - 4))
                used_nb = True
            if rec["below"] and rng.random() < 0.65:
                _, _, nb = rec["below"][0]
                ny1, ny2 = int(round(nb[1] * sy)), int(round(nb[3] * sy))
                frac = rng.uniform(0.45, 1.05)
                py2 = min(H, max(py2, int(ny1 + frac * max(12, ny2 - ny1)) + 4))
                used_nb = True
            if not used_nb:
                py1 = max(0, py1 - int(bh * rng.uniform(0.10, 0.25)) - rng.randint(10, 36))
                py2 = min(H, py2 + int(bh * rng.uniform(0.08, 0.22)) + rng.randint(8, 30))
            px1 = max(0, px1 - int(bw * rng.uniform(0.02, 0.08)) - rng.randint(6, 22))
            px2 = min(W, px2 + int(bw * rng.uniform(0.02, 0.08)) + rng.randint(6, 22))

        elif task == "formula":
            # Swallow surrounding prose lines / equation labels above, below, and horizontally
            if rec["above"] and rng.random() < 0.70:
                _, _, nb = rec["above"][0]
                ny1, ny2 = int(round(nb[1] * sy)), int(round(nb[3] * sy))
                py1 = max(0, min(py1, ny2 - rng.randint(18, min(68, max(20, ny2 - ny1)))))
            else:
                py1 = max(0, py1 - int(bh * rng.uniform(0.22, 0.60)) - rng.randint(14, 42))
            if rec["below"] and rng.random() < 0.70:
                _, _, nb = rec["below"][0]
                ny1, ny2 = int(round(nb[1] * sy)), int(round(nb[3] * sy))
                py2 = min(H, max(py2, ny1 + rng.randint(18, min(68, max(20, ny2 - ny1)))))
            else:
                py2 = min(H, py2 + int(bh * rng.uniform(0.22, 0.60)) - 0 + rng.randint(14, 42))
            px1 = max(0, px1 - int(bw * rng.uniform(0.08, 0.28)) - rng.randint(12, 48))
            px2 = min(W, px2 + int(bw * rng.uniform(0.08, 0.28)) + rng.randint(12, 48))

        else:  # text block
            # IMPORTANT: for OCR:, only apply realistic homography/pad bleed (clipped edge slivers,
            # NOT whole extra unrelated paragraphs so the target text remains unambiguous!).
            py1 = max(0, py1 - rng.randint(4, 18))
            py2 = min(H, py2 + rng.randint(4, 18))
            px1 = max(0, px1 - rng.randint(4, 20))
            px2 = min(W, px2 + rng.randint(4, 20))

        im_pert = page_rgb.crop((px1, py1, px2, py2))
        if rng.random() < 0.85:
            im_pert = apply_screen_photo_degradation(im_pert, rng)
        return im_tight, im_pert


# ---------------------------------------------------------------------------
# 4. Cross-View Self-Distillation LoRA Trainer
# ---------------------------------------------------------------------------

def build_training_schedule(verified: list[dict], seed: int = 20261228) -> list[dict]:
    rng = random.Random(seed + 303)
    items = []
    for rec in verified:
        task = rec["task"]
        if task == "table":
            items.append({"rec": rec, "mode": "perturbed", "view": 0})
            items.append({"rec": rec, "mode": "perturbed", "view": 1})
            items.append({"rec": rec, "mode": "clean_anchor", "view": 0})
        elif task == "formula":
            items.append({"rec": rec, "mode": "perturbed", "view": 0})
            if rng.random() < 0.70:
                items.append({"rec": rec, "mode": "perturbed", "view": 1})
            if rng.random() < 0.45:
                items.append({"rec": rec, "mode": "clean_anchor", "view": 0})
        else:
            items.append({"rec": rec, "mode": "perturbed", "view": 0})
            if rng.random() < 0.45:
                items.append({"rec": rec, "mode": "clean_anchor", "view": 0})
    rng.shuffle(items)
    return items


def train_pc_isd(
    base_path: str,
    arm_name: str,
    train_items: list[dict],
    out_dir: Path,
    device: str = "cuda:0",
    epochs: int = 2,
    lr: float = 1.5e-4,
    grad_accum: int = 8,
    lora_r: int = 16,
    kl_weight: float = 0.5,
    seed: int = 20261228,
):
    from peft import LoraConfig, get_peft_model

    t0 = time.time()
    rng = random.Random(seed + 404)
    torch.manual_seed(seed)

    processor = AutoProcessor.from_pretrained(base_path, local_files_only=True)
    base_model = AutoModelForImageTextToText.from_pretrained(
        base_path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)

    for p in base_model.parameters():
        p.requires_grad_(False)

    attn_projs = {"q_proj", "k_proj", "v_proj", "o_proj"}
    target_modules = [
        name
        for name, _ in base_model.named_modules()
        if "language_model.layers." in name and name.rsplit(".", 1)[-1] in attn_projs
    ]
    assert target_modules, "No LoRA targets matched"

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r * 2,
        lora_dropout=0.05,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(
        f"\n[{arm_name}] LoRA r={lora_r} targets={len(target_modules)} | "
        f"trainable={trainable:,} / {total:,} ({100.0 * trainable / total:.3f}%) | "
        f"items={len(train_items)} x {epochs}ep",
        flush=True,
    )

    size_cfg = dict(processor.image_processor.size, longest_edge=1003520)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01
    )
    total_opt_steps = max(1, (len(train_items) * epochs + grad_accum - 1) // grad_accum)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(5, int(total_opt_steps * 0.08)), num_training_steps=total_opt_steps
    )

    model.train()
    optimizer.zero_grad()
    step = 0
    opt_step = 0
    skipped_long = 0
    stats = {
        "pert_ce_table": [], "pert_ce_formula": [], "pert_ce_text": [],
        "pert_kl": [], "anc_kl": [],
    }

    for ep in range(1, epochs + 1):
        order = list(train_items)
        rng.shuffle(order)
        for item in order:
            rec = item["rec"]
            mode = item["mode"]
            task = rec["task"]
            prompt = rec["prompt"]
            y_tight = rec["teacher_y"]

            im_tight, im_pert = make_page_contextual_crops(rec, mode, rng)

            def encode_pair(im: Image.Image):
                mp = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": prompt}]}]
                mf = mp + [{"role": "assistant", "content": [{"type": "text", "text": y_tight}]}]
                pb = processor.apply_chat_template(
                    mp, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
                    processor_kwargs={"images_kwargs": {"size": size_cfg}},
                )
                fb = processor.apply_chat_template(
                    mf, tokenize=True, add_generation_prompt=False, return_dict=True, return_tensors="pt",
                    processor_kwargs={"images_kwargs": {"size": size_cfg}},
                )
                return pb["input_ids"].size(1), fb

            p_len_t, fb_t = encode_pair(im_tight)
            if mode == "clean_anchor":
                p_len_s, fb_s = p_len_t, fb_t
            else:
                p_len_s, fb_s = encode_pair(im_pert)

            resp_t = fb_t["input_ids"].size(1) - p_len_t
            resp_s = fb_s["input_ids"].size(1) - p_len_s
            if (
                resp_t <= 1
                or resp_t != resp_s
                or fb_t["input_ids"].size(1) > 1450
                or fb_s["input_ids"].size(1) > 1450
            ):
                skipped_long += 1
                continue

            fb_t_dev = fb_t.to(device)
            with torch.no_grad(), model.disable_adapter():
                ref_logits = model(**fb_t_dev, use_cache=False).logits[:, p_len_t - 1 : -1, :].float()
                ref_log_probs = F.log_softmax(ref_logits, dim=-1)
                ref_probs = ref_log_probs.exp()
            if mode != "clean_anchor":
                del fb_t_dev
                fb_s_dev = fb_s.to(device)
            else:
                fb_s_dev = fb_t_dev

            stu_logits = model(**fb_s_dev, use_cache=False).logits[:, p_len_s - 1 : -1, :].float()
            stu_log_probs = F.log_softmax(stu_logits, dim=-1)
            tgt = fb_s_dev["input_ids"][:, p_len_s:]

            ce_loss = F.nll_loss(
                stu_log_probs.reshape(-1, stu_log_probs.size(-1)),
                tgt.reshape(-1),
                reduction="mean",
            )
            kl_loss = (ref_probs * (ref_log_probs - stu_log_probs)).sum(dim=-1).mean()

            if mode == "perturbed":
                loss = ce_loss + kl_weight * kl_loss
                stats[f"pert_ce_{task}"].append(float(ce_loss.detach()))
                stats["pert_kl"].append(float(kl_loss.detach()))
            else:
                loss = 0.2 * ce_loss + 1.0 * kl_loss
                stats["anc_kl"].append(float(kl_loss.detach()))

            (loss / grad_accum).backward()
            del fb_s_dev, ref_logits, ref_log_probs, ref_probs, stu_logits, stu_log_probs, loss

            step += 1
            if step % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                opt_step += 1
                if opt_step % 15 == 0 or opt_step == 1:
                    avg = lambda xs: sum(xs[-40:]) / max(len(xs[-40:]), 1)
                    print(
                        f"  [{arm_name}] ep={ep} opt={opt_step}/{total_opt_steps} ({time.time()-t0:.1f}s) | "
                        f"ce_tbl={avg(stats['pert_ce_table']):.3f} ce_frm={avg(stats['pert_ce_formula']):.3f} "
                        f"ce_txt={avg(stats['pert_ce_text']):.3f} pert_kl={avg(stats['pert_kl']):.3f} "
                        f"anc_kl={avg(stats['anc_kl']):.3f} skip={skipped_long}",
                        flush=True,
                    )

    if step % grad_accum != 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()

    adapter_dir = out_dir / arm_name / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(adapter_dir)
    print(f"[{arm_name}] Training done in {time.time()-t0:.1f}s (skipped={skipped_long}) -> {adapter_dir}", flush=True)

    merged = model.merge_and_unload().eval().requires_grad_(False)
    del optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()
    return merged, processor


@torch.inference_mode()
def evaluate_real5_details(model, processor, bench_root: Path, eval_suites: dict, device: str = "cuda:0") -> dict:
    """Save per-sample OmniDoc Clear vs Real5 Degraded scores so we can inspect worst-case recovery."""
    size_cfg = dict(processor.image_processor.size, longest_edge=1003520)
    out = {}
    for tag in ("real5_degraded",):
        rows = []
        for r in eval_suites[tag]:
            task = r["task"]
            lim = {"text": 512, "formula": 512, "table": 2048}[task]
            with Image.open((bench_root / r["image"]).resolve()) as im:
                pred = s2.generate_one(model, processor, im.convert("RGB"), r["prompt"], lim, device, size_cfg)
            if task == "text":
                score = round(100.0 * s2.edit_ratio(s2.norm_text_eval(r["gt"]), s2.norm_text_eval(pred)), 3)
                rows.append({"id": r.get("sample_id"), "task": task, "edit_pct": score, "pred_len": len(pred), "gt_len": len(r["gt"])})
            elif task == "formula":
                score = round(100.0 * s2.edit_ratio(s2.norm_formula_eval(r["gt"]), s2.norm_formula_eval(pred)), 3)
                rows.append({"id": r.get("sample_id"), "task": task, "edit_pct": score, "pred": pred[:180], "gt": r["gt"][:180]})
            elif task == "table":
                td, tds = compute_teds(pred, r["gt"])
                rows.append({"id": r.get("sample_id"), "task": task, "teds_pct": round(100.0 * td, 2), "teds_s_pct": round(100.0 * tds, 2)})
        out[tag] = rows
    return out


def main() -> None:
    ap = ArgumentParser()
    ap.add_argument("--base-model", default="/mnt/g/models/paddleocr-vl-18")
    ap.add_argument("--bench-root", default="data/benchmarks")
    ap.add_argument("--baseline-json", default="runs/route1_step2_pilot/baseline_eval.json")
    ap.add_argument("--output", default="runs/track2_real5_pilot")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--kl-weight", type=float, default=0.5)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    bench_root = Path(args.bench_root)

    # Exact same untouched eval suites as Route 1!
    eval_suites, _ = s2.select_eval_suites(bench_root)
    repeated_dir = Path("runs/evidence/repeated-spelling")
    files = {}
    samples = repeated.roster(bench_root, repeated_dir, True, files)
    design_path = repeated_dir / "design.json"
    files[str(design_path)] = digest(design_path)
    rep_frames = list(hist_probe.carriers(repeated_dir, samples, files))

    results = {}
    base_json = Path(args.baseline_json)
    if base_json.exists():
        results["baseline"] = json.loads(base_json.read_text(encoding="utf-8"))
        print(f"Reusing baseline_eval.json from {base_json}", flush=True)

    # Stage 1: Collect strictly disjoint full-page blocks & extract native-dialect teacher cache
    candidates = collect_disjoint_blocks(bench_root, max_tables=120, max_formulas=150, max_texts=180)
    verified = build_or_load_teacher_cache(
        args.base_model, candidates, out_dir / "teacher_cache.jsonl", device=args.device
    )
    train_items = build_training_schedule(verified)
    n_pert = sum(1 for x in train_items if x["mode"] == "perturbed")
    n_anc = sum(1 for x in train_items if x["mode"] == "clean_anchor")
    print(f"Training schedule ready: total={len(train_items)} (perturbed={n_pert}, clean_anchor={n_anc})", flush=True)

    # Stage 2: Train Page-Contextual Invariance Self-Distillation LoRA
    arm_name = "pc_isd_L0_17"
    merged, proc = train_pc_isd(
        args.base_model,
        arm_name=arm_name,
        train_items=train_items,
        out_dir=out_dir,
        device=args.device,
        epochs=args.epochs,
        lr=args.lr,
        lora_r=args.lora_r,
        kl_weight=args.kl_weight,
    )

    # Stage 3: Full held-out evaluation (1.00x merged greedy)
    results[arm_name] = s2.evaluate_arm(
        arm_name, merged, proc, bench_root, eval_suites, rep_frames, device=args.device
    )
    (out_dir / f"{arm_name}_eval.json").write_text(
        json.dumps(results[arm_name], ensure_ascii=False, indent=2), encoding="utf-8"
    )

    details = evaluate_real5_details(merged, proc, bench_root, eval_suites, device=args.device)
    (out_dir / f"{arm_name}_real5_details.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    (out_dir / "summary.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nAll Track 2 results saved to {out_dir / 'summary.json'}", flush=True)

    del merged, proc
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

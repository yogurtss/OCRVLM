#!/usr/bin/env python3
"""Reproduce a 36-photo transfer check matched to the public digital development crops."""

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from PIL import Image

from ocr_mech.config import digest, read, save
from ocr_mech.data.omnidoc16 import REVISION as DIGITAL_REVISION
from ocr_mech.data.server import read_rows, validate_manifest, write_rows

REVISION = "1db6dc4fb3ce6eea762f6b23cedfec10918d7566"
PHOTO = "Real5-OmniDocBench-Screen-Photography"
LOCK = ROOT / "configs/datasets/screen_check.lock.json"
SEED = 20261226


def selected(rows, filenames, *, exclude=None):
    """Select within pre-existing task and difficulty strata. No predictions."""

    def rank(row):
        return sha256(f"{SEED}/photo/{row['sample_id']}".encode()).digest()

    chosen = []
    tasks = ("text", "table", "formula") if exclude is None else ("text", "table")
    for task in tasks:
        quotas = (8, 8) if exclude is not None else (5, 7) if task == "formula" else (8, 4)
        for tier, n in zip(("target", "simple"), quotas, strict=True):
            candidates = [
                r
                for r in rows
                if r["task"] == task
                and r["tier"] == tier
                and r["meta"]["parent_page"] in filenames
                and (exclude is None or r["sample_id"] not in exclude)
            ]
            if len(candidates) < n:
                raise ValueError(f"Insufficient {tier} {task} photos")
            chosen += sorted(candidates, key=rank)[:n]
    return chosen


def obtain(root, name, download):
    if Path(name).name != name or name in (".", ".."):
        raise ValueError(name)
    path = root / "raw/Real5-OmniDocBench" / PHOTO / name
    if not path.exists():
        path = root / "public_mini/screen_pages" / name
    if not path.is_file():
        if not download:
            raise FileNotFoundError(f"Missing {path}. Use --download to fetch only selected pages")
        url = f"https://huggingface.co/datasets/PaddlePaddle/Real5-OmniDocBench/resolve/{REVISION}/{PHOTO}/{quote(name)}"
        path.parent.mkdir(exist_ok=True, parents=True)
        for i in range(4):
            try:
                with urlopen(url, timeout=90) as stream:
                    content = stream.read()
                tmp = path.with_suffix(path.suffix + ".part")
                tmp.write_bytes(content)
                with Image.open(tmp) as im:
                    im.verify()
                tmp.replace(path)
                break
            except OSError:
                if i == 3:
                    raise
                time.sleep(2**i)
    return path


def estimate(clear, photo, bbox):
    """Estimate one whole-page projective transform from image features, never OCR or GT."""
    import cv2

    cv2.setRNGSeed(SEED)
    cv2.setNumThreads(1)

    def features(path, edge):
        with Image.open(path) as im:
            gray = np.asarray(im.convert("L"))
        scale = min(1.0, edge / max(gray.shape))
        small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        key, desc = cv2.SIFT_create(nfeatures=7000, contrastThreshold=0.018).detectAndCompute(
            small, None
        )
        if desc is None or len(desc) < 8:
            raise ValueError(f"Missing page anchors on {path}")
        return np.array([e.pt for e in key], np.float32) / scale, desc

    a, x = features(clear, 1900)
    b, y = features(photo, 2500)
    matches = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=80)).knnMatch(x, y, k=2)
    good = [m for m, n in matches if m.distance < 0.78 * n.distance]
    if len(good) < 8:
        raise ValueError(f"Insufficient matches {photo}")
    src = np.array([a[m.queryIdx] for m in good])
    dst = np.array([b[m.trainIdx] for m in good])
    matrix, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 5.0, maxIters=5000, confidence=0.999)
    if matrix is None or inliers.sum() < 8:
        raise ValueError(f"Unreliable match {photo}")
    x0, y0, x1, y1 = bbox
    corners = np.array([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]], np.float32)
    quad = cv2.perspectiveTransform(corners, matrix)[0]
    with Image.open(photo) as im:
        size = im.size
    with Image.open(clear) as im:
        w, h = im.size
    page = cv2.perspectiveTransform(
        np.array([[[0, 0], [w, 0], [w, h], [0, h]]], np.float32), matrix
    )[0]
    coverage = cv2.contourArea(page) / (size[0] * size[1])
    if not cv2.isContourConvex(page) or not 0.1 < coverage < 1.2:
        raise ValueError(f"Unreliable page projection {photo}")
    rect = np.r_[
        np.maximum(0, np.floor(quad.min(0))), np.minimum(size, np.ceil(quad.max(0)))
    ].astype(int)
    if min(rect[2:] - rect[:2]) < 12 or not cv2.isContourConvex(quad):
        raise ValueError(f"Invalid projected block {photo}")
    return dict(
        bbox=rect.tolist(),
        inliers=int(inliers.sum()),
        matches=len(good),
        coverage=round(coverage, 4),
        quad=np.round(quad.astype(float), 2).tolist(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bench-root", type=Path, default=os.getenv("OCR_BENCH_ROOT", "data/benchmarks")
    )
    parser.add_argument("--download", action="store_true")
    parser.add_argument(
        "--init-index",
        type=Path,
        help="First selection only. JSON array of Screen-Photography paths.",
    )
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument(
        "--repeat", action="store_true", help="32 additional paired text and table blocks"
    )
    args = parser.parse_args()
    root = args.bench_root
    dest = root / "public_mini"
    test = dest / "test.jsonl"
    rows = read_rows(test)
    split = "screen_repeat" if args.repeat else "screen_check"
    lock = LOCK.with_name(split + ".lock.json")
    exclude = set(read(LOCK)["items"]) if args.repeat else None
    if args.init_index:
        if lock.exists():
            raise ValueError("The selection is already locked")
        filenames = {Path(s).name for s in read(args.init_index) if s.startswith(PHOTO + "/")}
        selection = selected(rows, filenames, exclude=exclude)
        info = dict(
            revision=REVISION,
            digital_revision=DIGITAL_REVISION,
            digital_manifest_sha256=digest(test),
            seed=SEED,
            items={},
        )
    else:
        info = read(lock)
        if exclude and set(info["items"]) & exclude:
            raise ValueError("Repeated screen captures")
        if (
            info["revision"] != REVISION
            or info["digital_revision"] != DIGITAL_REVISION
            or digest(test) != info["digital_manifest_sha256"]
        ):
            raise ValueError("Different paired image revision or digital split")
        by_id = {r["sample_id"]: r for r in rows}
        selection = [by_id[s] for s in info["items"]]
    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = list(
            pool.map(lambda r: obtain(root, r["meta"]["parent_page"], args.download), selection)
        )
    if args.download_only:
        return
    (dest / "screen_crops").mkdir(exist_ok=True)
    pairs = []
    for r, p in zip(selection, paths, strict=True):
        sid = r["sample_id"]
        if args.init_index:
            clear = root / "raw/OmniDocBench/images" / p.name
            if not clear.exists():
                clear = dest / "pages" / p.name
            item = estimate(clear, p, r["meta"]["bbox"])
            item["photo_sha256"] = digest(p)
            info["items"][sid] = item
        item = info["items"][sid]
        if item["photo_sha256"] != digest(p):
            raise ValueError(f"Different photograph for {sid}")
        output = dest / "screen_crops" / f"{sid}.png"
        with Image.open(p) as im:
            crop = im.crop(item["bbox"]).convert("RGB")
            pixel_hash = sha256(crop.tobytes()).hexdigest()
            crop.save(output)
        meta = dict(
            r["meta"], paired_clear_block_id=sid, bbox=item["bbox"], inliers=item["inliers"]
        )
        pairs.append(
            dict(
                r,
                source="real5_omnidocbench_block",
                image=str(output.relative_to(root)),
                sample_id="screen_" + sid,
                quadrant="Q3_degraded_normal",
                split=split,
                pixel_sha256=pixel_hash,
                meta=meta,
            )
        )
        print(sid, r["task"], r["tier"], item["inliers"], item["matches"], crop.size, flush=True)
    manifest = dest / (split + ".jsonl")
    write_rows(manifest, pairs)
    validate_manifest(manifest, root, [dest / "dev.jsonl"])
    if args.init_index:
        save(lock, info)
    print(len(pairs), len({r["group_id"] for r in pairs}), digest(manifest))


if __name__ == "__main__":
    main()

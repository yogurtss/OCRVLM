#!/usr/bin/env python3
"""Pair additional multi-line regions of previously visited pages with screen photographs."""

from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image
import yaml

from build_screen_check import PHOTO, REVISION, estimate, obtain
from ocr_mech.config import digest, read, save
from ocr_mech.data.omnidoc16 import ANNOTATION_SHA256, REVISION as DIGITAL, document_id
from ocr_mech.data.public_mini import rectangle
from ocr_mech.data.server import read_rows, validate_manifest, write_rows
from ocr_mech.data.single_reader import content, pixel_hash

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "configs/datasets/text_coverage.lock.json"
SEED = 20261230


def existing(bench):
    files = yaml.safe_load(LOCK.with_name("public_mini.yaml").read_text())["history"]
    groups, texts, names = set(), set(), set()
    history = files + [
        "public_mini/" + s + ".jsonl"
        for s in ("dev", "test", "natural_dev", "screen_check", "screen_repeat")
    ]
    hashes = {}
    for source in history:
        path = bench / source
        hashes[source] = digest(path)
        for r in read_rows(path):
            if not r["group_id"].startswith("omnidoc_"):
                continue
            groups.add(document_id(r["group_id"]))
            if r.get("gt"):
                texts.add(content(r["gt"]))
            parent = r.get("meta", {}).get("parent_page")
            if parent:
                names.add(parent)
    return groups, texts, names, hashes


def candidate(box, text, used):
    if not box or not 80 <= len(text) <= 310 or any(c in text for c in ("$", "\\", "<", "�")):
        return False
    normalized = content(text)
    width, height = box[2] - box[0], box[3] - box[1]
    return (
        len(normalized) >= 60
        and normalized not in used
        and height >= 32
        and 0.4 <= width / height <= 4
    )


def clear(bench, name):
    if Path(name).name != name:
        raise ValueError("Expected a single page filename")
    first = bench / "raw/OmniDocBench/images" / name
    return first if first.is_file() else bench / "public_mini/pages" / name


def block(page, index):
    info = page["page_info"]
    element = page["layout_dets"][index]
    if element["category_type"] != "text_block" or element.get("ignore"):
        return None, ""
    return rectangle(element["poly"], info["width"], info["height"]), (
        element.get("text") or ""
    ).strip()


def select(bench, pages, size):
    """Draw at most one block per source document. No OCR used for eligibility or registration."""
    seen, used, names, hashes = existing(bench)
    pool = defaultdict(list)
    for i, page in enumerate(pages):
        info = page["page_info"]
        name = info["image_path"]
        group = document_id(name)
        if group not in seen or not clear(bench, name).is_file():
            continue
        if info["page_attribute"]["data_source"] in ("note", "historical_document"):
            continue
        try:
            obtain(bench, name, False)
        except FileNotFoundError:
            continue
        for j in range(len(page["layout_dets"])):
            bbox, text = block(page, j)
            if candidate(bbox, text, used):
                pool[group].append((i, j))

    def rank(x):
        return sha256(f"coverage/{SEED}/{x}".encode()).digest()

    selected, failures = [], []
    for g in sorted(pool, key=rank):
        if len(selected) == size:
            break
        i, j = min(pool[g], key=rank)
        page = pages[i]
        bbox, text = block(page, j)
        if content(text) in used:
            continue
        name = page["page_info"]["image_path"]
        src = clear(bench, name)
        photograph = obtain(bench, name, False)
        try:
            alignment = estimate(src, photograph, bbox)
        except ValueError:
            failures.append((i, j))
            continue
        projected = alignment["bbox"]
        if min(projected[2] - projected[0], projected[3] - projected[1]) < 28:
            failures.append((i, j))
            continue
        selected.append(
            dict(
                page=i,
                block=j,
                seen_crop_page=name in names,
                image_sha256=digest(src),
                photo_sha256=digest(photograph),
                mapping=alignment,
            )
        )
        used.add(content(text))
        print(len(selected), i, j, alignment["inliers"], flush=True)
    if len(selected) != size:
        raise ValueError(f"Only {len(selected)} groups available, expected {size}")
    return dict(
        seed=SEED,
        digital=DIGITAL,
        photo=REVISION,
        annotation=ANNOTATION_SHA256,
        history=hashes,
        pool=len(pool),
        failures=failures,
        selected=selected,
        source=PHOTO,
    )


def materialize(bench, pages, lock):
    if (lock["seed"], lock["digital"], lock["photo"], lock["annotation"]) != (
        SEED,
        DIGITAL,
        REVISION,
        ANNOTATION_SHA256,
    ):
        raise ValueError("Unexpected data provenance")
    dest = bench / "text_coverage"
    dest.mkdir(exist_ok=True, parents=True)
    ids, pixels, texts, rows = set(), set(), set(), []
    for item in lock["selected"]:
        i, j = item["page"], item["block"]
        page = pages[i]
        info = page["page_info"]
        name = info["image_path"]
        group = document_id(name)
        box, gt = block(page, j)
        if group in ids or not candidate(box, gt, texts):
            raise ValueError("Invalid or repeated selection")
        ids.add(group)
        texts.add(content(gt))
        src = clear(bench, name)
        photo = obtain(bench, name, False)
        if digest(src) != item["image_sha256"] or digest(photo) != item["photo_sha256"]:
            raise ValueError(f"Changed page {i}")
        for key, path, region, source in (
            ("digital", src, box, "omnidocbench_block"),
            ("photo", photo, item["mapping"]["bbox"], "real5_omnidocbench_block"),
        ):
            sid = f"coverage_{key}_{i:04}_{j:03}"
            file = dest / (sid + ".png")
            with Image.open(path) as im:
                cropped = im.convert("RGB").crop(region)
            pixel = pixel_hash(cropped)
            if pixel in pixels:
                raise ValueError("Repeated pixels")
            pixels.add(pixel)
            if not file.exists():
                cropped.save(file)
            with Image.open(file) as stored:
                if pixel_hash(stored) != pixel:
                    raise ValueError(f"Stale crop at {file}")
            attr = info["page_attribute"]
            rows.append(
                dict(
                    sample_id=sid,
                    source=source,
                    task="text",
                    group_id=group,
                    split="paired_text",
                    quadrant="Q2_normal_clear" if key == "digital" else "Q3_degraded_normal",
                    granularity="block",
                    prompt="OCR:",
                    lang=attr["language"],
                    gt=gt,
                    spans=[],
                    stratum="paragraph",
                    tier="target",
                    image=str(file.relative_to(bench)),
                    pixel_sha256=pixel,
                    meta=dict(
                        parent_page=name,
                        page_index=i,
                        block_index=j,
                        data_source=attr["data_source"],
                        bbox=region,
                        pair=f"{i:04}_{j:03}",
                        inliers=item["mapping"]["inliers"],
                    ),
                )
            )
    manifest = dest / "paired_text.jsonl"
    with TemporaryDirectory(dir=dest) as tmp:
        path = Path(tmp) / manifest.name
        write_rows(path, rows)
        validate_manifest(path, bench, [])
        sha = digest(path)
        if lock.get("manifest", sha) != sha or (manifest.exists() and digest(manifest) != sha):
            raise ValueError("Unexpected paired manifest")
        if not manifest.exists():
            path.replace(manifest)
    print(len(ids), "groups", len(rows), "blocks", sha)
    return sha


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bench", type=Path, default=Path("data/benchmarks"))
    ap.add_argument("--init", action="store_true")
    ap.add_argument("--pairs", type=int, default=48)
    args = ap.parse_args()
    ann = args.bench / "raw/OmniDocBench/OmniDocBench.json"
    if digest(ann) != ANNOTATION_SHA256:
        raise ValueError("Unknown annotation")
    pages = read(ann)
    if args.init:
        if LOCK.exists():
            raise FileExistsError(LOCK)
        lock = select(args.bench, pages, args.pairs)
    else:
        lock = read(LOCK)
    sha = materialize(args.bench, pages, lock)
    if args.init:
        save(LOCK, dict(lock, manifest=sha))


if __name__ == "__main__":
    main()

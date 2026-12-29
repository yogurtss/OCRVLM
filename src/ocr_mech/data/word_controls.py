"""Unused real word crops from previously selected pages and new ordinary controls."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
import re
from zipfile import ZipFile

from PIL import Image

from ..config import digest, read
from .faithful_words import GROUPS, make
from .server import read_rows


def overlap(a, b):
    return a[2] > b[0] and b[2] > a[0] and a[3] > b[1] and b[3] > a[1]


def supplements(root, lock):
    """Only pages already selected for the previous word localization experiment."""
    boxes = defaultdict(list)
    for file in GROUPS["repeat"]:
        if digest(root / file) != lock["inputs"][file]:
            raise ValueError("Changed parent block roster")
        for row in read_rows(root / file):
            if row["source"] == "chaos_bench_block":
                boxes[row["group_id"]].append(row["meta"]["crop_box"])
    path = root / "word_regions/repeat.jsonl"
    if digest(path) != lock["sets"]["repeat"]["digest"]:
        raise ValueError("Previous word manifest changed")
    prior = {(r["group_id"], r["pixel_sha256"], r["gt"], r["alternative"]) for r in read_rows(path)}
    if len(prior) != lock["sets"]["repeat"]["n"] or {k[0] for k in prior} != set(boxes):
        raise ValueError("Wrong word localization scope")
    seen, result, partial = set(), [], []
    raw = root / "raw/CHAOS-Bench/CHAOS-Bench"
    for page in map(json.loads, (raw / "CHAOS-Bench.jsonl").read_text().splitlines()):
        key = "chaos_" + page["data_id"]
        if key not in boxes:
            continue
        with Image.open(raw / page["image"]) as source:
            for j, label in enumerate(page["change"]):
                box = [round(q * source.size[i % 2] / 1000) for i, q in enumerate(label["bbox"])]
                crop = source.crop(box).convert("RGB")
                visible, other = label["ocr_ans"], label["origin_ans"]
                signature = key, hashlib.sha256(crop.tobytes()).hexdigest(), visible, other
                if signature in prior:
                    seen.add(signature)
                    continue
                uid = f"sibling_{key}_{j}"
                if any(overlap(box, b) for b in boxes[key]):
                    partial.append(uid)
                    continue
                result.append(make(root, crop, uid, key, visible, other, "corrupted", page_box=box))
    if seen != prior or any(r["pixel_sha256"] in {v[1] for v in seen} for r in result):
        raise ValueError("Old crops did not match the original page or leaked into the new data")
    return result, partial


def choose_controls(words, page, size):
    """At most four words and one numeric field on each page. Keep distinct boxes."""
    bins = defaultdict(dict)
    for word in words:
        x, y, w, h = word["box"]
        text = word["text"]
        if not (0 <= x < w <= size[0] and 0 <= y < h <= size[1] and w - x >= 8 and h - y >= 10):
            continue
        if re.fullmatch("[A-Za-z]{4,18}", text):
            kind = "letters"
        elif (
            re.fullmatch(r"[A-Za-z0-9.,/#$:%()-]{5,18}", text)
            and sum(c.isdigit() for c in text) >= 5
        ):
            kind = "numbers"
        else:
            continue
        box = tuple(word["box"])
        code = hashlib.sha256(f"20261230:{page}:{box}".encode()).hexdigest()
        bins[kind].setdefault(code, (box, text))
    for kind, limit in (("letters", 4), ("numbers", 1)):
        for code in sorted(bins[kind])[:limit]:
            yield kind, *bins[kind][code]


def ordinary(root, archive):
    """The previously used simple and numeric controls are all from testing_data."""
    from_group = "dataset/training_data/"
    forbidden = {r["group_id"] for r in read_rows(root / "word_regions/ordinary.jsonl")}
    with ZipFile(archive) as data:
        pages = sorted(
            p
            for p in data.namelist()
            if p.startswith(from_group + "annotations/") and p.endswith(".json")
        )
        if len(pages) != 149:
            raise ValueError("Unexpected FUNSD train archive")
        for path in pages:
            page = Path(path).stem
            group = "funsd_" + page.split("_")[0]
            if group in forbidden:
                raise ValueError("Shared form")
            words = [w for field in json.loads(data.read(path))["form"] for w in field["words"]]
            with Image.open(io.BytesIO(data.read(from_group + "images/" + page + ".png"))) as im:
                for j, (kind, box, label) in enumerate(choose_controls(words, page, im.size)):
                    x, y, r, b = box
                    crop = (
                        max(0, x - 2),
                        max(0, y - 2),
                        min(im.width, r + 2),
                        min(im.height, b + 2),
                    )
                    uid = f"train_funsd_{page}_{j}"
                    yield make(
                        root, im.crop(crop), uid, group, label, None, kind, page_box=list(crop)
                    )


def build(root, archive, manifest):
    lock = read(manifest)
    path = root / "word_regions/ordinary.jsonl"
    if digest(path) != lock["sets"]["ordinary"]["digest"]:
        raise ValueError("Changed original FUNSD controls")
    corrupted, partial = supplements(root, lock)
    return {"siblings": corrupted, "controls": list(ordinary(root, archive))}, partial

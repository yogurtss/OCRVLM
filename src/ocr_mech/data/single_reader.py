"""Independent, passage-filtered CASIA pilot. Never use the mixed historical training pool."""

import io
import json
import random
import unicodedata
from hashlib import sha256
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

from ..config import digest, save
from .server import read_rows, write_rows

REVISION = "2974a15ceab0657047a28d2a71b76bd7544d4663"
CASIA = {
    "train": "fd792322853a13fd90f12a4030f186627c8853f79e1959eb012066b82dafd9c6",
    "validation": "da8d70fec8b1339384a671d88e21e75a39e293c072a53133ab51548edaf5bea6",
    "test": "5ebead0104bc49952468ac98a65f6852c7a27b13fbb2c0603e79ded73610d02a",
}
LOCAL = (
    "vis_dev", "vis_check", "vis_probe", "vis_sibling", "vis_shift", "vis_reserve",
    "vis_extent", "vis_cover", "hwdb_check", "hwdb_repeat", "hwdb_extent",
)


def content(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text) if c.isalnum())


def grams(key, k=8):
    return {key[i : i + k] for i in range(len(key) - k + 1)}


def eligible(text):
    return (
        10 <= len(content(text))
        and len(text) <= 46
        and text == text.strip()
        and all(c not in text for c in "�□#@\r\n")
    )


def draw(labels, blocks, size, seed, taken, forbidden_indices=()):
    """Consecutive file blocks limit the number of repeated source passages in held-out data."""
    rng = random.Random(seed)
    start = rng.randrange(len(labels) // 80 - blocks)
    ids = list(range(start * 80, (start + blocks) * 80))
    rng.shuffle(ids)
    selected = []
    for i in ids:
        key = content(labels[i])
        if i in forbidden_indices or key in taken or not eligible(labels[i]):
            continue
        taken.add(key)
        selected.append(i)
        if len(selected) == size:
            return selected
    raise ValueError(f"Only {len(selected)} eligible examples, requested {size}")


def training_ids(labels, reserved, seed):
    """Only accept original train strings with no normalized eight-character evaluation match."""
    forbidden = {g for key in reserved for g in grams(key)}
    used = set(reserved)
    order = list(range(len(labels)))
    random.Random(seed).shuffle(order)
    for i in order:
        text = labels[i]
        key = content(text)
        if key in used or not eligible(text) or not grams(key).isdisjoint(forbidden):
            continue
        used.add(key)
        yield i


def local_rows(bench, suite):
    if suite not in LOCAL:
        raise ValueError(suite)
    return [dict(r, image=str(bench / r["image"])) for r in read_rows(bench / "public_mini" / (suite + ".jsonl"))]


def pixel_hash(image):
    return sha256(image.convert("RGB").tobytes()).hexdigest()


def export(source, out, split, selected, labels, seen):
    keep = set(selected)
    root = out / "images" / split
    root.mkdir(parents=True, exist_ok=True)
    found = {}
    off = 0
    for batch in pq.ParquetFile(source).iter_batches(batch_size=100, columns=["image"]):
        for i in range(off, off + len(batch)):
            if i not in keep:
                continue
            with Image.open(io.BytesIO(batch.column(0)[i - off].as_py()["bytes"])) as raw:
                im = raw.convert("RGB")
            pixels = pixel_hash(im)
            if pixels in seen:
                if split == "train":
                    continue
                raise ValueError(f"Duplicated image in {split} at {i}")
            seen.add(pixels)
            sid = f"casia_{split}_{i:05d}"
            path = root / (sid + ".png")
            im.save(path, compress_level=1)
            found[i] = dict(
                sample_id=sid, image=str(path), source="casia_hwdb2", split=split, gt=labels[i],
                group_id=f"casia_{split}_file_{i // 80:03d}", task="text", prompt="OCR:",
                pixel_sha256=pixels, meta={"row_index": i},
            )
        off += len(batch)
    rows = [found[i] for i in selected if i in found]
    write_rows(out / (split + ".jsonl"), rows)
    return len(rows)


def prepare(train, validation, test, out, bench, seed=20261226):
    """Retain original public splits and use held-out text only to blacklist training passages."""
    out = Path(out)
    paths = {"train": train, "test": test, "validation": validation}
    splits = {}
    for name, path in paths.items():
        if digest(path) != CASIA[name]:
            raise ValueError(f"Unexpected version for {path}")
        splits[name] = pq.read_table(path, columns=["text"])["text"].to_pylist()
    local = [r for suite in LOCAL for r in local_rows(bench, suite)]
    reserved = {content(r["gt"]) for r in local}
    seen = {r["pixel_sha256"] for r in local if r.get("pixel_sha256")}
    for r in local:
        if not r.get("pixel_sha256"):
            with Image.open(r["image"]) as image:
                seen.add(pixel_hash(image))
    old = {r["meta"]["row_index"] for r in local if r["source"] == "casia_hwdb2"}
    ids = {
        "test": draw(splits["test"], 16, 768, seed + 2, reserved, old),
        "validation": draw(splits["validation"], 10, 512, seed + 1, reserved),
    }
    ids["train"] = list(training_ids(splits["train"], reserved, seed))
    stats = {}
    for split, selected in ids.items():
        stats[split] = export(paths[split], out, split, selected, splits[split], seen)
        print(split, stats[split], flush=True)
    lock = dict(
        revision=REVISION, sha256=CASIA, seed=seed, n=stats, blocked_gram_length=8,
        manifest={s: digest(out / (s + ".jsonl")) for s in ids},
        public_mini={s: digest(bench / "public_mini" / (s + ".jsonl")) for s in LOCAL},
    )
    save(out / "lock.json", lock)
    return lock


def locked_rows(out, split):
    lock = json.loads((out / "lock.json").read_text())
    path = out / (split + ".jsonl")
    if lock["sha256"] != CASIA or digest(path) != lock["manifest"][split]:
        raise ValueError(f"Unverified CASIA split at {path}")
    return read_rows(path)

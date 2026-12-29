#!/usr/bin/env python3
"""Rebuild the two follow-up line sets from ID-only locks, without reading model outputs."""

from __future__ import annotations

import argparse
import io
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
from PIL import Image

from audit_public_history import vis_row
from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows, validate_manifest, write_rows
from ocr_mech.data.single_reader import (
    CASIA,
    LOCAL,
    content,
    eligible,
    grams,
    locked_rows,
    pixel_hash,
)

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "configs/datasets/evidence_lines.lock.json"
SEED = 20261227


def rank(item):
    return sha256(f"{SEED}/scope/{item}".encode()).digest()


def casia_indices(labels, forbidden, excluded_blocks, n=512, per_block=8):
    """Round-robin over file blocks. No old eight-character passage in any selection."""
    by_block = defaultdict(list)
    for i, label in enumerate(labels):
        if i // 80 not in excluded_blocks and eligible(label):
            if grams(content(label)).isdisjoint(forbidden):
                by_block[i // 80].append(i)
    seen, order, chosen = set(), sorted(by_block, key=rank), []
    for ids in by_block.values():
        ids.sort(key=rank, reverse=True)
    for _ in range(per_block):
        for block in order:
            while by_block[block]:
                i = by_block[block].pop()
                key = content(labels[i])
                if key not in seen:
                    seen.add(key)
                    chosen.append(i)
                    if len(chosen) == n:
                        return chosen
                    break
    raise ValueError(f"Only {len(chosen)} eligible CASIA rows")


def vis_candidates(bench, history, quotas=None):
    """One additional line per *previously observed* document. Exclude historical rows."""
    raw = bench / "raw/VisCGEC/dataset"
    allowed = {
        r["group_id"]
        for name in ("vis_check", "vis_probe", "vis_dev", "vis_reserve")
        for r in read_rows(bench / "public_mini" / (name + ".jsonl"))
    }
    paths = [
        bench / folder / name
        for folder in ("mini_suite", "full_suite")
        for name in (
            "mini_paddle_dev.jsonl",
            "mini_paddle_lock.jsonl",
            "train_pool.jsonl",
            "full_train_pool.jsonl",
            "full_paddle_eval.jsonl",
        )
        if (bench / folder / name).is_file()
    ]
    old = [*history, *(r for p in paths for r in read_rows(p) if r["source"] == "viscgec")]
    used = {r["sample_id"] for r in old}
    texts = {r["gt"] for r in old}
    hashes = {digest(bench / r["image"]) for r in old if r["source"] == "viscgec"}
    options = []
    for split in ("train", "valid", "test"):
        for entry in read(raw / "Visual_text" / (split + "set.json")):
            if "viscgec_" + entry["img_id"].split("_")[0] not in allowed:
                continue
            key = split + "_" + entry["img_id"]
            if "viscgec_" + key not in used and entry["source_text"] not in texts:
                options.append(vis_row(entry, key, "local_followup", raw, bench))
    options.sort(key=lambda row: rank(row["sample_id"]))
    groups, ids = set(), []
    for kinds, target in quotas or (
        ({"typo"}, 24),
        ({"normal_exact", "normal_handwriting"}, 72),
        ({"other_gec"}, 128),
    ):
        for row in options:
            if row["meta"]["kind"] not in kinds or row["group_id"] in groups or row["gt"] in texts:
                continue
            sha = digest(bench / row["image"])
            if sha in hashes:
                continue
            hashes.add(sha)
            texts.add(row["gt"])
            groups.add(row["group_id"])
            ids.append(row["sample_id"].removeprefix("viscgec_"))
            target -= 1
            if not target:
                break
        if target:
            raise ValueError(f"Insufficient unseen rows for {kinds}")
    return ids


def select(bench, labels, pilot):
    history = [r for s in LOCAL for r in read_rows(bench / "public_mini" / (s + ".jsonl"))]
    val = locked_rows(pilot, "validation")
    previous = [*history, *val, *locked_rows(pilot, "train")]
    forbidden = {g for r in previous for g in grams(content(r["gt"]))}
    blocks = {r["meta"]["row_index"] // 80 for r in val}
    return dict(
        seed=SEED,
        validation_sha256=CASIA["validation"],
        exclusions=read(pilot / "lock.json")["manifest"],
        excluded_validation_blocks=sorted(blocks),
        casia=casia_indices(labels, forbidden, blocks),
        vis=vis_candidates(bench, history),
    )


def casia_rows(bench, source, labels, ids, *, split="validation"):
    if split not in {"test", "validation"}:
        raise ValueError("Unknown CASIA file")
    prefix, group = (
        ("casia_val", "casia_val_block") if split == "validation" else ("hwdb", "hwdb_block")
    )
    keep = set(ids)
    rows = {}
    offset = 0
    for batch in pq.ParquetFile(source).iter_batches(batch_size=128, columns=["image"]):
        for i in range(offset, offset + len(batch)):
            if i not in keep:
                continue
            sid = f"{prefix}_{i:05d}"
            path = bench / "evidence_lines" / (sid + ".png")
            with Image.open(io.BytesIO(batch.column(0)[i - offset].as_py()["bytes"])) as raw:
                image = raw.convert("RGB")
            path.parent.mkdir(exist_ok=True, parents=True)
            if not path.exists():
                image.save(path, compress_level=1)
            with Image.open(path) as saved:
                if pixel_hash(saved) != pixel_hash(image):
                    raise ValueError(f"Different pixels at {path}")
            rows[i] = dict(
                sample_id=sid,
                source="casia_hwdb2",
                task="text",
                prompt="OCR:",
                lang="zh",
                group_id=f"{group}_{i // 80:03d}",
                spans=[],
                gt=labels[i],
                quadrant="Q3_degraded_normal",
                granularity="line",
                split=split,
                image=str(path.relative_to(bench)),
                pixel_sha256=pixel_hash(image),
                meta={"row_index": i, "grouping": "file_block_80"},
            )
        offset += len(batch)
    return [rows[i] for i in ids]


def publish_manifests(bench, batches, expected):
    """Check both proposed manifests and both destinations before publishing either."""
    root = bench / "evidence_lines"
    root.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=root) as stage:
        paths = {}
        for name, rows in batches.items():
            temporary = Path(stage) / (name + ".jsonl")
            write_rows(temporary, rows)
            validate_manifest(temporary, bench, [])
            paths[name] = digest(temporary)
            if expected is not None and paths[name] != expected[name]:
                raise ValueError(f"Unexpected data for {name}")
            target = root / temporary.name
            if target.exists() and paths[name] != digest(target):
                raise ValueError(f"Refusing to overwrite changed manifest {target}")
        for name in batches:
            target = root / (name + ".jsonl")
            if not target.exists():
                (Path(stage) / target.name).replace(target)
    return paths


def restore(bench, source, labels, lock):
    if lock["seed"] != SEED or lock["validation_sha256"] != CASIA["validation"]:
        raise ValueError("Unexpected evidence lock")
    for name, size in (("vis", 224), ("casia", 512)):
        if len(lock[name]) != size or len(set(lock[name])) != size:
            raise ValueError(f"Expected {size} distinct {name} IDs")
    vis = vis_rows(bench, lock["vis"], "local_followup")
    casia = casia_rows(bench, source, labels, lock["casia"])
    return finalize(bench, vis, casia, lock)


def vis_rows(bench, selection, split_name):
    raw = bench / "raw/VisCGEC/dataset"
    keys = set(selection)
    records = {}
    for split in ("train", "valid", "test"):
        for entry in read(raw / "Visual_text" / (split + "set.json")):
            key = split + "_" + entry["img_id"]
            if key in keys:
                row = vis_row(entry, key, split_name, raw, bench)
                with Image.open(bench / row["image"]) as image:
                    row["pixel_sha256"] = pixel_hash(image)
                records[key] = row
    return [records[k] for k in selection]


def finalize(bench, vis, casia, lock):
    if len({r["group_id"] for r in vis}) != len(vis):
        raise ValueError("Repeated VisCGEC document")
    if any(i // 80 in lock["excluded_validation_blocks"] for i in lock["casia"]):
        raise ValueError("CASIA validation block reused")
    if len({r["pixel_sha256"] for r in vis + casia}) != len(vis) + len(casia):
        raise ValueError("Repeated image")
    batches = dict(vis_followup=vis, hwdb_followup=casia)
    paths = publish_manifests(bench, batches, lock.get("manifests"))
    for name, rows in batches.items():
        print(
            name,
            len(rows),
            len({r["group_id"] for r in rows}),
            paths[name],
            Counter(r["meta"].get("kind", "line") for r in rows),
        )
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", type=Path, default=Path("data/benchmarks"))
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--init-from-pilot", type=Path, help="Create initial lock only")
    args = parser.parse_args()
    if digest(args.validation) != CASIA["validation"]:
        raise ValueError("Use the pinned Teklia CASIA-HWDB2-line validation parquet")
    labels = pq.read_table(args.validation, columns=["text"])["text"].to_pylist()
    if args.init_from_pilot:
        if LOCK.exists():
            raise FileExistsError(LOCK)
        lock = select(args.bench, labels, args.init_from_pilot)
    else:
        lock = read(LOCK)
    manifests = restore(args.bench, args.validation, labels, lock)
    if args.init_from_pilot:
        save(LOCK, dict(lock, manifests=manifests))


if __name__ == "__main__":
    main()

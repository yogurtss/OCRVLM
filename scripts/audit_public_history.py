#!/usr/bin/env python3
"""Check what supports the old 1,128-item claim, without loading model weights."""

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ocr_mech.config import digest, read
from ocr_mech.data.omnidoc16 import document_id
from ocr_mech.data.server import read_rows, validate_manifest, write_rows
from ocr_mech.metrics.public_mini import summarize

FILES = {
    "mini_lock": "mini_suite/mini_paddle_lock.jsonl",
    "real_lock": "table_struct/real_table_lock.jsonl",
    "virgin_lock": "full_suite/virgin_tri_task_lock.jsonl",
    "virgin_lock_v2": "full_suite/virgin_tri_task_lock_v2.jsonl",
    "cf_lock": "table_struct/cf_table_lock.jsonl",
}
REFERENCE = {
    "mini_dev": "mini_suite/mini_paddle_dev.jsonl",
    "real_dev": "table_struct/real_table_dev.jsonl",
    "train_pool": "full_suite/full_train_pool.jsonl",
}


def export_lines(root):
    """Reuse real handwriting lines from existing benchmark manifests, one per document."""
    used = set()
    others = []
    suites = {
        "vis_dev": [REFERENCE["mini_dev"]],
        "vis_check": [FILES[k] for k in ("mini_lock", "virgin_lock", "virgin_lock_v2")],
        "vis_reserve": ["full_suite/full_paddle_eval.jsonl"],
        "vis_probe": [REFERENCE["train_pool"]],
    }
    for name, files in suites.items():
        rows = [r for path in files for r in read_rows(root / path) if r["source"] == "viscgec"]
        if name == "vis_reserve":
            rows = [r for r in rows if r["group_id"] not in used]
        if name == "vis_probe":
            # A separate *development* check of the local blur veto. Never a formal test.
            selected = []
            seen = set(used)
            ordered = sorted(
                rows, key=lambda r: sha256(("20261226/" + r["sample_id"]).encode()).digest()
            )
            for quadrant, n in [("Q1_faithful", 80), ("Q3_degraded_normal", 50)]:
                for r in ordered:
                    if r["group_id"] in seen or r["quadrant"] != quadrant:
                        continue
                    selected.append(r)
                    seen.add(r["group_id"])
                    n -= 1
                    if not n:
                        break
                if n:
                    raise ValueError("Insufficient document groups in train pool")
            rows = selected
        groups = {r["group_id"] for r in rows}
        if not rows or len(groups) != len(rows) or groups & used:
            raise ValueError(f"Missing or overlapping VisCGEC lines in {name}")
        used.update(groups)
        manifest = root / "public_mini" / (name + ".jsonl")
        write_rows(manifest, rows)
        validate_manifest(manifest, root, others)
        others.append(manifest)
        print(name, len(rows), Counter(r["quadrant"] for r in rows))
    dev = [
        r
        for r in read_rows(root / REFERENCE["mini_dev"])
        if r["source"] in {"viscgec", "omnidocbench_block", "real5_omnidocbench_block"}
    ]
    write_rows(root / "public_mini/natural_dev.jsonl", dev)
    print("natural_dev including vis_dev", len(dev))


def vis_row(r, key, destination, raw, root):
    from build_mini_suite import classify_viscgec

    split, doc, number = key.split("_")
    source, canonical = r["source_text"], r["target_text"]
    kind, spans = classify_viscgec(source, canonical)
    path = raw / "Visual_image" / split / f"{doc}_{number}.png"
    return dict(
        sample_id="viscgec_" + key,
        source="viscgec",
        split=destination,
        quadrant="Q1_faithful" if kind == "typo" else "Q3_degraded_normal",
        task="text",
        prompt="OCR:",
        granularity="line",
        lang="zh",
        degradation="handwriting",
        group_id="viscgec_" + doc,
        image=str(path.relative_to(root)),
        gt=source,
        canonical=canonical,
        spans=spans,
        meta=dict(orig_split=split, kind=kind),
    )


def sibling_lines(index, lock, raw, root, quotas=(100, 50), *, name="vis_sibling"):
    """New lines only. The writers intentionally come from local development documents."""
    previous = [r for spec in lock["suites"].values() for r in spec["ids"]]
    order = ["vis_sibling", "vis_extent", "vis_cover"]
    for suite in order[: order.index(name)]:
        previous.extend(
            r["sample_id"].removeprefix("viscgec_")
            for r in read_rows(root / "public_mini" / (suite + ".jsonl"))
        )
    local = {
        key.split("_")[1]
        for suite in ("vis_dev", "vis_check", "vis_probe", "vis_reserve")
        for key in lock["suites"][suite]["ids"]
    }
    used_text = {index[key]["source_text"] for key in previous}
    used_images = {
        digest(root / vis_row(index[key], key, "", raw, root)["image"]) for key in previous
    }
    groups = set()
    choices = []
    tag = name.removeprefix("vis_")
    salt = "20261226/more/" if tag == "sibling" else f"20261226/{tag}/"
    for k in sorted(set(index) - set(previous), key=lambda k: sha256((salt + k).encode()).digest()):
        if k.split("_")[1] not in local:
            continue
        choices.append(vis_row(index[k], k, "local_" + tag, raw, root))
    rows = []
    for allowed, n in zip([{"typo"}, {"normal_exact", "normal_handwriting"}], quotas, strict=True):
        for row in choices:
            if (
                row["meta"]["kind"] not in allowed
                or row["group_id"] in groups
                or row["gt"] in used_text
            ):
                continue
            sha = digest(root / row["image"])
            if sha in used_images:
                continue
            used_images.add(sha)
            used_text.add(row["gt"])
            groups.add(row["group_id"])
            rows.append(row)
            n -= 1
            if not n:
                break
        if n:
            raise ValueError("Missing eligible local lines")
    out = root / "public_mini" / f"{name}.jsonl"
    write_rows(out, rows)
    validate_manifest(
        out, root, [root / "public_mini" / (k + ".jsonl") for k in ("server_vis", "vis_shift")]
    )
    print(name, len(rows), len(groups), digest(out))


def restore_lines(root, with_sibling=False, with_extent=False, with_cover=False):
    """Recreate the exact development selections from the public VisCGEC release."""
    from build_mini_suite import classify_viscgec

    lock = read(ROOT / "configs/datasets/vis_lines.lock.json")
    raw = root / "raw/VisCGEC/dataset"
    index = {}
    for split in ("train", "valid", "test"):
        for entry in read(raw / "Visual_text" / (split + "set.json")):
            index[split + "_" + entry["img_id"]] = entry
    # The historical LoRA smoke used train_729_11. Keep the whole group out.
    seen = {"729"}
    manifests = []
    for name, spec in lock["suites"].items():
        rows = []
        current = set()
        if name == "vis_shift":
            untouched = sorted(
                key
                for key, r in index.items()
                if key.split("_")[1] not in seen
                and classify_viscgec(r["source_text"], r["target_text"])[0] == "other_gec"
            )
            if untouched != spec["ids"]:
                raise ValueError("The independent writing sample has changed")
        for key in spec["ids"]:
            r = index[key]
            split, doc, number = key.split("_")
            if doc in seen or (doc in current and name not in {"server_vis", "vis_shift"}):
                raise ValueError(f"Duplicate VisCGEC document {doc}")
            current.add(doc)
            rows.append(vis_row(r, key, spec["split"], raw, root))
        image_hash = sha256("".join(digest(root / r["image"]) for r in rows).encode()).hexdigest()
        manifest_hash = sha256(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
        ).hexdigest()
        if image_hash != spec["images_sha256"] or manifest_hash != spec["manifest_sha256"]:
            raise ValueError(f"Unexpected {name} release or labels, expected {lock['revision']}")
        file = root / "public_mini" / (name + ".jsonl")
        write_rows(file, rows)
        validate_manifest(file, root, manifests)
        manifests.append(file)
        seen.update(current)
        print(name, len(rows), len(current), digest(file))
    if with_sibling or with_extent or with_cover:
        sibling_lines(index, lock, raw, root)
    if with_extent or with_cover:
        sibling_lines(index, lock, raw, root, quotas=(64, 32), name="vis_extent")
    if with_cover:
        sibling_lines(index, lock, raw, root, quotas=(96, 96), name="vis_cover")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bench-root", type=Path, default=os.getenv("OCR_BENCH_ROOT", ROOT / "data/benchmarks")
    )
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs/ds_dcd_lockbox")
    parser.add_argument("--model", default="paddleocr_vl18")
    parser.add_argument(
        "--export-lines",
        action="store_true",
        help="Reuse VisCGEC and real dev rows from local manifests",
    )
    parser.add_argument(
        "--from-viscgec", action="store_true", help="Only require the public VisCGEC release"
    )
    parser.add_argument(
        "--with-sibling",
        action="store_true",
        help="Use additional lines from the same local documents",
    )
    parser.add_argument("--with-extent", action="store_true", help="Extra span-fusion check")
    parser.add_argument(
        "--with-cover", action="store_true", help="Further unseen lines in local groups"
    )
    args = parser.parse_args()
    if args.from_viscgec:
        restore_lines(args.bench_root, args.with_sibling, args.with_extent, args.with_cover)
        return
    if args.export_lines:
        export_lines(args.bench_root)
        return
    groups = {}
    slices = defaultdict(list)
    base = {}
    method = {}
    rows = []
    for name, path in (REFERENCE | FILES).items():
        batch = read_rows(args.bench_root / path)
        keys = {document_id(r["group_id"]) for r in batch if r["group_id"].startswith("omnidoc_")}
        if name in FILES:
            print(
                name, "document overlaps", {k: len(v & keys) for k, v in groups.items() if v & keys}
            )
            rows.extend(batch)
            directory = args.out_dir / name / args.model
            for dst, decoder in ((base, "baseline"), (method, "bvce_c3e")):
                results = {r["sample_id"]: r for r in read_rows(directory / (decoder + ".jsonl"))}
                if set(results) != {r["sample_id"] for r in batch} or results.keys() & dst.keys():
                    raise ValueError(f"Ambiguous prediction IDs in {directory}")
                dst.update(results)
            for r in batch:
                source = r["source"]
                if source.startswith(("omnidoc", "real5_", "cf_")) or source == "viscgec":
                    r["group_id"] = (
                        document_id(r["group_id"]) if source != "viscgec" else r["group_id"]
                    )
                    slices[
                        source.split("_")[0].replace("omnidocbench", "omnidoc"), r["task"]
                    ].append(r)
        groups[name] = keys
    print("Manifest sources", len(rows), Counter(r["source"] for r in rows))
    for key, batch in sorted(slices.items()):
        for dst in (method, base):
            for r in batch:
                p = dst[r["sample_id"]]
                p["at_limit"] = (
                    p["n_tokens"] >= {"text": 512, "table": 4096, "formula": 1024}[r["task"]]
                )
        summary = summarize(batch, base, method)
        print(
            key,
            "n/groups",
            len(batch),
            summary["groups"],
            "changed",
            summary["changes"],
            "exact +,-",
            summary["wrong_to_correct"],
            summary["correct_to_wrong"],
        )
        for metric in ("CER", "token_error", "legacy_CER", "TEDS", "TEDS-S"):
            m = summary["metrics"].get(metric)
            if m:
                print(
                    metric,
                    *(round(m[k], 6) for k in ("baseline", "method", "delta")),
                    m["wins"],
                    m["losses"],
                )
    context = args.out_dir / "context_transfer" / args.model
    for task in ("rowspan", "nested"):
        outcomes = []
        for decoder in ("baseline", "bvce_c3e"):
            file = context / f"{task}_{decoder}.jsonl"
            with file.open() as stream:
                batch = [json.loads(line) for line in stream if line.strip()]
            info = {r["id"]: bool(r["ok"]) for r in batch}
            if len(info) != len(batch):
                raise ValueError(f"Duplicate ID in {file}")
            outcomes.append(info)
            print(task, decoder, len(info), sum(info.values()))
        a, b = outcomes
        if a.keys() != b.keys():
            raise ValueError("Different context IDs")
        print("relation W/L", sum(b[k] and not a[k] for k in a), sum(a[k] and not b[k] for k in a))


if __name__ == "__main__":
    main()

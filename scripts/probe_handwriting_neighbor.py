#!/usr/bin/env python3
"""A one-glyph lookahead probe, on actual handwriting and symmetric synthetic controls."""

import argparse
import csv
import os
import sys
from collections import Counter
from pathlib import Path
from statistics import fmean

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.adapters.ctc import LineCTC
from ocr_mech.config import digest, read, save
from ocr_mech.data.paired_glyphs import merge_kind, partner_views
from ocr_mech.data.render import local_font
from ocr_mech.data.server import read_rows
from ocr_mech.experiments.merge_probe import blurred_triple, compare_neighbors, triple_boxes
from ocr_mech.interventions.line_evidence import align_frames
from ocr_mech.metrics.faithful import contrast, reading
from ocr_mech.metrics.public_mini import paired_interval


def attach_greedy_path(folder, records):
    """Check actual greedy ID equality at the decision, independently of labels elsewhere."""
    from tokenizers import Tokenizer

    manifest = folder.parent / "manifest.jsonl"
    path = folder / "baseline.jsonl"
    cfg = read(folder / "run.json")
    tokenizer = Tokenizer.from_file(str(Path(cfg["model"]["path"]) / "tokenizer.json"))
    encode = lambda s: tokenizer.encode(s, add_special_tokens=False).ids
    base = {r["sample_id"]: r for r in read_rows(path)}
    rows = read_rows(manifest)
    mismatches = sum(encode(v["pred"]) != v["token_ids"] for v in base.values())
    cases = [(r["sample_id"], contrast(r, s)) for r in rows for s in r["spans"]]
    for (key, pair), record in zip(cases, records, strict=True):
        if record["sample_id"] != key or record["pos"] != pair[0]:
            raise ValueError("Sample order changed")
        a, b = encode(pair[2]), encode(pair[3])
        pivot = next(i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y)
        ids = base[key]["token_ids"]
        record["greedy_query"] = ids[:pivot] == a[:pivot] and len(ids) > pivot
        winner = {"source": a, "corrected": b}.get(record["state"])
        record["greedy_match"] = bool(winner and ids[: pivot + 1] == winner[: pivot + 1])
    print(
        folder,
        "noncanonical",
        mismatches,
        "/",
        len(base),
        "matched among corrected",
        sum(x["greedy_match"] and x["state"] == "corrected" for x in records),
        flush=True,
    )


def effects(scores, channel, field):
    if field in ("synthetic_source", "synthetic_edited", "synthetic_bias"):
        vals = scores["synthetic"][channel]
        a = vals[1] - vals[2]
        b = vals[7] - vals[8]
        return dict(synthetic_source=a, synthetic_edited=b, synthetic_bias=(a + b) / 2)[field]
    raw, left, target, right = scores["real"][channel]
    return dict(
        right_minus_left=right - left,
        right_minus_clear=right - raw,
        left_minus_clear=left - raw,
        clear_minus_target=raw - target,
    )[field]


def summary(rows):
    records = [x for x in rows if x["kind"]]
    for kind in ("right", "single", "reverse_right", "left", "reverse_left"):
        case = [r for r in records if r["kind"] == kind]
        if not case:
            continue
        for subset, sub in [
            ("all", case),
            ("same_query", [r for r in case if r["same_query"]]),
            ("greedy_match", [r for r in case if r["greedy_match"]]),
            ("corrected", [r for r in case if r["state"] == "corrected"]),
            ("source", [r for r in case if r["state"] == "source"]),
        ]:
            for field in (
                "right_minus_left",
                "right_minus_clear",
                "left_minus_clear",
                "clear_minus_target",
                "synthetic_bias",
                "synthetic_source",
                "synthetic_edited",
            ):
                group = [r for r in sub if r.get("boxes") or field.startswith("synthetic")]
                if not group:
                    continue
                ids = [r["group_id"] for r in group]
                for channel, base, compare in [
                    ("first", "native", "split"),
                    ("full", "native", "split"),
                    ("first_minus_full", "native", "split"),
                ]:

                    def diff(r, method, field=field, channel=channel):
                        if channel == "first_minus_full":
                            return effects(r[method], "first", field) - effects(
                                r[method], "full", field
                            )
                        return effects(r[method], channel, field)

                    a = [diff(x, base) for x in group]
                    b = [diff(x, compare) for x in group]
                    d = [x - y for x, y in zip(a, b, strict=True)]
                    vals = {}
                    for label, x in zip(("native", "split", "interaction"), (a, b, d), strict=True):
                        lo, hi = paired_interval(x, ids)
                        vals.update(
                            {
                                label: fmean(x),
                                label + "_lo": lo,
                                label + "_hi": hi,
                                label + "_positive": sum(z > 0 for z in x),
                            }
                        )
                    yield dict(
                        kind=kind,
                        subset=subset,
                        field=field,
                        channel=channel,
                        total=len(sub),
                        n=len(group),
                        groups=len(set(ids)),
                        **vals,
                    )


@torch.inference_mode()
def run(args):
    results = []
    font = local_font(dict(language="zh", font_size=36))
    for model in args.models:
        groups = set()
        records = []
        ctx = None
        for suite in args.suites:
            folder = args.matrix / suite / model
            cfg = read(folder / "run.json")
            manifest = folder.parent / "manifest.jsonl"
            if digest(manifest) != cfg["manifest_sha256"]:
                raise ValueError("Manifest changed")
            if args.cached:
                prior = read(folder / "handwriting_neighbor.json")
                if (
                    prior["manifest"] != digest(manifest)
                    or prior["baseline"] != digest(folder / "baseline.jsonl")
                    or prior["font"] != digest(Path(font.path))
                ):
                    raise ValueError("Cached inputs changed")
                local = prior["rows"]
                current = {r["group_id"] for r in local}
                if groups & current:
                    raise ValueError("Document overlap")
                groups.update(current)
                attach_greedy_path(folder, local)
                records.extend(local)
                continue
            key = (
                cfg["model"]["path"],
                cfg["runtime"]["longest_edge"],
                (cfg["methods"].get("span_fusion") or cfg["methods"]["line_evidence"])["root"],
            )
            if ctx is None:
                checkpoint = key
                ctx = line_context(cfg["model"], cfg["runtime"], args.device)
                ctc = LineCTC(key[2], args.device)
            if key != checkpoint:
                raise ValueError("Model changed")
            rows = read_rows(manifest)
            batch = {r["group_id"] for r in rows}
            if batch & groups:
                raise ValueError("Document overlap")
            groups.update(batch)
            base = {r["sample_id"]: r["pred"] for r in read_rows(folder / "baseline.jsonl")}
            local = []
            for row in rows:
                image = None
                for span in row["spans"]:
                    pair = contrast(row, span)
                    kind = merge_kind(ctx, pair)
                    sid = row["sample_id"]
                    entry = dict(
                        sample_id=sid,
                        pos=pair[0],
                        kind=kind,
                        group_id=row["group_id"],
                        state=reading(pair, base[sid]),
                    )
                    local.append(entry)
                    if kind is None:
                        continue
                    if image is None:
                        with Image.open(args.bench_root / row["image"]) as raw:
                            image = raw.convert("RGB")
                        text, prob = ctc.read(image)
                        width = ctc.processor.get_target_size([(image.height, image.width)]).width
                        centers = align_frames(
                            prob, min(1.0, width / ctc.processor.pad_size["width"])
                        )
                    boxes = triple_boxes(pair, text, centers, image.size)
                    synthetic = compare_neighbors(ctx, pair, partner_views(pair, font, 1))
                    entry.update(boxes=boxes, same_query=synthetic["same_query"])
                    actual = (
                        compare_neighbors(ctx, pair, blurred_triple(image, boxes)) if boxes else {}
                    )
                    for mode in ("native", "split"):
                        entry[mode] = dict(synthetic=synthetic[mode], real=actual.get(mode))
            print(model, suite, Counter(x["kind"] for x in local), flush=True)
            save(
                folder / "handwriting_neighbor.json",
                dict(
                    manifest=digest(manifest),
                    font=digest(Path(font.path)),
                    baseline=digest(folder / "baseline.jsonl"),
                    rows=local,
                ),
            )
            attach_greedy_path(folder, local)
            records.extend(local)
        if not args.cached:
            del ctx, ctc
        results.extend(dict(model=model, **r) for r in summary(records))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        for r in results:
            writer.writerow({k: round(v, 7) if isinstance(v, float) else v for k, v in r.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    parser.add_argument(
        "--bench-root", type=Path, default=os.getenv("OCR_BENCH_ROOT", "data/benchmarks")
    )
    parser.add_argument("--models", nargs="+", default=["paddle18", "paddle16"])
    parser.add_argument("--suites", nargs="+", default=["vis_check", "vis_probe"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--cached", action="store_true", help="Summarize existing diagnostics on CPU"
    )
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())

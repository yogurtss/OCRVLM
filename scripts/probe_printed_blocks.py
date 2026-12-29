#!/usr/bin/env python3
"""Read printed strips without target boxes, then compare frozen OCR interventions."""

from __future__ import annotations

import argparse
import csv
import gc
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

from PIL import Image
import torch

from run_hncd_config import load_config
from ocr_mech.adapters import ctc
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.experiments import printed_blocks
from ocr_mech.interventions import printed_words, word_consensus, word_check, word_views
from ocr_mech.metrics.mini_cases import archive_groups
from ocr_mech.metrics.printed_blocks import compare_blocks
from ocr_mech.metrics.omni_upstream import upstream_pairs, REVISIONS

SUITES = ("dev", "mini", "virgin", "virgin_v2")
SOURCES = {"omnidocbench_block", "real5_omnidocbench_block", "chaos_bench_block"}
LOCK = Path(__file__).resolve().parents[1] / "configs/datasets/word_regions.lock.json"


@lru_cache(maxsize=None)
def file_hash(path):
    return digest(path)


def rows_for(cfg, suite):
    rel = cfg["suites"][suite]["manifest"]
    path = Path(cfg["bench_root"]) / rel
    if file_hash(path) != read(LOCK)["inputs"][rel]:
        raise ValueError("Unexpected block manifest")
    return [r for r in read_rows(path) if r["source"] in SOURCES and r["task"] == "text"]


def entry_path(args, suite, row, stage):
    folder = args.root / suite / stage
    key = row["sample_id"]
    filename = key + ".json"
    if len((filename + ".tmp").encode("utf8")) > 255 or any(c in key for c in ("/", "\\", "\0")):
        # A page title embedded in the ID may exceed Linux's filename limit.
        return folder / "_by_digest" / (sha256(key.encode("utf8")).hexdigest() + ".json")
    return folder / filename


def protocol(args, image):
    return dict(
        code=[file_hash(m.__file__) for m in (ctc, printed_words, word_views)],
        device=args.device,
        revision=ctc.REVISION,
        image=file_hash(image),
    )


def local_spec(cfg, args, model, base, regions):
    return dict(
        code=[file_hash(m.__file__) for m in (word_consensus, word_check, printed_blocks)],
        device=args.device,
        model=cfg["models"][model],
        prefix=base["pred"],
        limit=base["at_limit"],
        regions=file_hash(regions),
        seed=cfg["seed"],
        runtime=cfg["runtime"],
    )


def checked(path, spec):
    result = read(path)
    if result["protocol"] != spec:
        raise ValueError(f"Stale protocol in {path}")
    return result["result"]


def load_image(path):
    with Image.open(path) as im:
        return im.convert("RGB")


def baselines(args, suite, model):
    path = args.matrix / suite / model / "baseline.jsonl"
    return path, {r["sample_id"]: r for r in read_rows(path)}


@torch.inference_mode()
def cache(cfg, args, model):
    ctx = None
    for suite in args.suites:
        rows = rows_for(cfg, suite)
        table = baselines(args, suite, model)[1] if model != "pp6" else None
        for i, row in enumerate(rows):
            image = Path(cfg["bench_root"]) / row["image"]
            path = entry_path(args, suite, row, model)
            spec = protocol(args, image)
            if model != "pp6":
                blocks = entry_path(args, suite, row, "pp6")
                regions = checked(blocks, spec)
                base = table[row["sample_id"]]
                spec = local_spec(cfg, args, model, base, blocks)
            if path.exists():
                checked(path, spec)
            else:
                if model == "pp6":
                    if ctx is None:
                        ctx = ctc.LineCTC(
                            cfg["optional_methods"]["evidence_lines"]["root"], args.device
                        )
                    value = list(printed_words.detected_words(ctx, load_image(image)))
                else:
                    claims = printed_blocks.candidates(base, regions)
                    if not printed_blocks.requests(claims):
                        value = []
                    else:
                        if ctx is None:
                            ctx = line_context(cfg["models"][model], cfg["runtime"], args.device)
                        value = printed_blocks.verify(ctx, load_image(image), claims)
                if ctx is not None and any(p.requires_grad for p in ctx.model.parameters()):
                    raise ValueError("The recognition model must be frozen")
                save(path, dict(protocol=spec, result=value))
            if i % 10 == 0 or i + 1 == len(rows):
                print(model, suite, i + 1, "of", len(rows), flush=True)
    del ctx
    gc.collect()
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()


def evaluate(cfg, args):
    pair = upstream_pairs(args.upstream_root)
    data, inputs = {}, {"revisions": REVISIONS}
    for suite in args.suites:
        data[suite] = rows_for(cfg, suite)
        source = Path(cfg["bench_root"]) / cfg["suites"][suite]["manifest"]
        inputs[str(source)] = file_hash(source)
    groups = {name: archive_groups(rows) for name, rows in data.items()}
    if len(data) > 1:
        groups["combined"] = archive_groups([r for records in data.values() for r in records])
    scores = []
    for model in args.models:
        result = defaultdict(dict)
        for suite in args.suites:
            src, table = baselines(args, suite, model)
            inputs[str(src)] = file_hash(src)
            for row in data[suite]:
                image = Path(cfg["bench_root"]) / row["image"]
                sid = row["sample_id"]
                base = table[sid]
                blocks = entry_path(args, suite, row, "pp6")
                regions = checked(blocks, protocol(args, image))
                inputs[str(blocks)] = file_hash(blocks)
                checks = None
                if not args.detector_only:
                    path = entry_path(args, suite, row, model)
                    checks = checked(path, local_spec(cfg, args, model, base, blocks))
                    inputs[str(path)] = file_hash(path)
                for k, item in printed_blocks.variants(base, regions, checks).items():
                    result[k][sid] = item
        for group, rows in groups.items():
            scores.extend(
                dict(group=group, model=model, **v) for v in compare_blocks(rows, result, pair=pair)
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf8", newline="") as f:
        keys = list(dict.fromkeys(k for s in scores for k in s))
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(scores)
    save(args.output.with_suffix(".inputs.json"), inputs)
    print(len(scores), "scores", args.output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--suites", nargs="+", choices=SUITES, required=True)
    p.add_argument("--models", nargs="+", default=["paddle18", "paddle16", "ovis"])
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--matrix", type=Path)
    p.add_argument("--upstream-root", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--stage", required=True, choices=["detect", "verify", "score"])
    p.add_argument("--detector-only", action="store_true")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.stage != "detect" and args.matrix is None:
        p.error("Need --matrix for the original transcriptions")
    if args.stage == "score" and (args.output is None or args.upstream_root is None):
        p.error("Need --output and --upstream-root for scoring")
    if "dev" in args.suites and len(args.suites) > 1:
        p.error("Separate development from held-out scores")
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    if args.stage == "detect":
        cache(cfg, args, "pp6")
    elif args.stage == "verify":
        for model in args.models:
            cache(cfg, args, model)
    else:
        evaluate(cfg, args)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Replay saved clean OCR histories with a factorial exchange of attention and recurrent state."""

import argparse
import csv
import gc
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from run_hncd_config import load_config
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, read, save
from ocr_mech.data.edge_pairs import LEVELS, canvases, choose_pairs
from ocr_mech.data.edge_order import order_controls
from ocr_mech.data.edge_validation import validation_pairs
from ocr_mech.metrics.stop_routes import summarize_routes
from ocr_mech.tracing.stop_routes import replay_routes

ROOT = Path(__file__).resolve().parents[1]
NAMES = (*LEVELS, "reversed", "flipped")


def run_probe(context, root, a, b, source):
    with Image.open(root / a["image"]) as target, Image.open(root / b["image"]) as donor:
        views = canvases(target, donor)
    extra, seams = order_controls(views[LEVELS.index("three_quarters")])
    trials = source["trials"]
    ids = trials["clean"]["ids"]
    if context.tok.decode(ids, skip_special_tokens=True) != trials["clean"]["pred"]:
        raise ValueError("Clean token IDs no longer match the reader")
    batch = context.prepare(views + extra, "text")
    result = replay_routes(context, batch, ids, NAMES)
    result.update(target=a["sample_id"], donor=b["sample_id"], seams=seams)
    odds = {name: t["log_odds"][0] for name, t in result["views"].items()}
    odds["clean"] = result["views"]["half"]["log_odds"][-1]
    result["drift"] = {name: odds[name] - trials[name]["stop_log_odds"] for name in LEVELS}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "configs/server.yaml")
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--validation", action="store_true")
    p.add_argument("--models", nargs="+", default=["paddle18", "paddle16", "ovis"])
    p.add_argument("--limit", type=int)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--cached", action="store_true")
    args = p.parse_args()
    cfg = load_config(args.config)
    root = Path(cfg["bench_root"])
    torch.manual_seed(cfg["seed"])
    if args.validation:
        pairs = validation_pairs(root, read(ROOT / "configs/datasets/evidence_lines.lock.json"))
    else:
        pairs = choose_pairs(root)
    if args.limit is not None:
        if not 1 <= args.limit <= len(pairs):
            p.error("Invalid limit")
        pairs = pairs[: args.limit]
    protocol = {
        f: digest(ROOT / "src/ocr_mech" / f)
        for f in (
            "tracing/stop_routes.py",
            "tracing/stop_probe.py",
            "data/edge_pairs.py",
            "data/edge_order.py",
            "data/edge_validation.py",
        )
    }
    summary, checks = [], {}
    for model in args.models:
        spec = cfg["models"][model]
        context, records = None, []
        for i, (a, b) in enumerate(pairs):
            rel = Path(model) / f"{i:03d}.json"
            path = args.output / rel
            parent = read(args.source / rel)
            record = parent["item"]
            if (record["target"], record["donor"]) != (a["sample_id"], b["sample_id"]):
                raise ValueError("Pair mismatch")
            for k, v in dict(model=spec, runtime=cfg["runtime"], device=args.device).items():
                if parent["provenance"][k] != v:
                    raise ValueError(f"Use the original {k}")
            provenance = dict(
                source_sha256=digest(args.source / rel), protocol=protocol, device=args.device
            )
            if path.is_file():
                prior = read(path)
                if prior["provenance"] != provenance:
                    raise ValueError(f"Stale probe at {path}")
                item = prior["item"]
            elif args.cached:
                raise FileNotFoundError(path)
            else:
                if context is None:
                    context = line_context(spec, cfg["runtime"], args.device)
                    if any(p.requires_grad for p in context.model.parameters()):
                        raise RuntimeError("Expected a frozen reader")
                item = run_probe(context, root, a, b, record)
                save(path, dict(provenance=provenance, item=item))
            records.append(item)
            if i % 4 == 0:
                print(model, i + 1, "of", len(pairs), flush=True)
        summary.extend(summarize_routes(records, model))
        drifts = [abs(v) for r in records for v in r["drift"].values()]
        checks[model] = dict(
            identity_max=max(v["identity_max"] for r in records for v in r["views"].values()),
            median_abs_drift=float(np.median(drifts)),
            max_abs_drift=max(drifts),
        )
        print(model, checks[model], flush=True)
        del context
        gc.collect()
        torch.cuda.empty_cache()
    path = args.output / f"effects_{len(pairs)}.csv"
    with path.open("w", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    save(path.with_suffix(".checks.json"), checks)


if __name__ == "__main__":
    main()

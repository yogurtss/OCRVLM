#!/usr/bin/env python3
"""Place exactly the same strokes on opposite sides of a fixed OCR target."""

import argparse
import csv
import gc
from pathlib import Path

import torch

from run_hncd_config import load_config
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, read, save
from ocr_mech.data.edge_position import transfer_pairs
from ocr_mech.data.edge_validation import validation_pairs
from ocr_mech.experiments.edge_position import position_effects
from ocr_mech.metrics.edge_position import summarize

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--models", nargs="+", default=["paddle18", "paddle16", "ovis"])
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--limit", type=int, default=32)
    p.add_argument("--transfer", action="store_true")
    p.add_argument("--cached", action="store_true")
    args = p.parse_args()
    if not 1 <= args.limit <= 32:
        p.error("Limit must be between 1 and 32")
    cfg = load_config(args.config)
    root = Path(cfg["bench_root"])
    torch.manual_seed(cfg["seed"])
    name = "line_transfer" if args.transfer else "evidence_lines"
    lock = ROOT / "configs/datasets" / f"{name}.lock.json"
    choose = transfer_pairs if args.transfer else validation_pairs
    pairs = choose(root, read(lock))[: args.limit]
    spec = dict(
        lock=digest(lock),
        runtime=cfg["runtime"],
        device=args.device,
        seed=cfg["seed"],
        protocol={
            f: digest(ROOT / "src/ocr_mech" / f)
            for f in (
                "experiments/edge_position.py",
                "data/edge_position.py",
                "data/edge_validation.py",
                "data/edge_pairs.py",
                "tracing/stop_probe.py",
            )
        },
    )
    summary = []
    for name in args.models:
        ctx = None
        model = cfg["models"][name]
        provenance = dict(spec, model=model)
        results = []
        for i, (a, b) in enumerate(pairs):
            path = args.output / name / f"{i:03d}.json"
            if path.exists():
                record = read(path)
                if record["provenance"] != provenance:
                    raise ValueError(f"Stale position probe {path}")
                item = record["item"]
            elif args.cached:
                raise FileNotFoundError(path)
            else:
                if ctx is None:
                    ctx = line_context(model, cfg["runtime"], args.device)
                    if any(p.requires_grad for p in ctx.model.parameters()):
                        raise RuntimeError("Unfrozen reader")
                item = position_effects(ctx, root, a, b)
                save(path, dict(provenance=provenance, item=item))
            if i % 4 == 0:
                print(name, i + 1, "of", len(pairs), flush=True)
            results.append(item)
        summary.extend(summarize(results, pairs, name))
        del ctx
        gc.collect()
        torch.cuda.empty_cache()
    path = args.output / f"effects_{len(pairs)}.csv"
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()

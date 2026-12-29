#!/usr/bin/env python3
"""Decode one frame per order under every cache-origin intervention and matched donors."""

import argparse
import csv
import gc
from pathlib import Path

import torch
from PIL import Image

from run_hncd_config import load_config
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, read, save
from ocr_mech.data import edge_pairs, edge_validation, edge_position
from ocr_mech.experiments import requested_line
from ocr_mech.metrics.free_routes import summarize
from ocr_mech.tracing import free_routes, stop_routes


def observe(ctx, root, pair, unrelated):
    strips = []
    for row in (*pair, *unrelated):
        with Image.open(root / row["image"]) as im:
            strips.append(edge_pairs.line_strip(im))
    scenes = requested_line.scenes
    trials = {}
    for order, original, donor in zip(
        requested_line.ORDERS, scenes(*strips[:2]), scenes(*strips[2:]), strict=True
    ):
        trials[order] = free_routes.generate(ctx, [*original, *donor[1:]])
    return dict(ids=[r["sample_id"] for r in (*pair, *unrelated)], trials=trials)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--requests", type=Path, help="Original native generation in probe_requested_line"
    )
    p.add_argument("--models", nargs="+", default=["paddle18", "paddle16", "ovis"])
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--cached", action="store_true")
    p.add_argument("--transfer", action="store_true")
    args = p.parse_args()
    cfg = load_config(args.config)
    root = Path(cfg["bench_root"])
    torch.manual_seed(cfg["seed"])
    if args.transfer:
        dataset, choose = "line_transfer", edge_position.transfer_pairs
    else:
        dataset, choose = "evidence_lines", edge_validation.validation_pairs
    lock = Path("configs/datasets") / (dataset + ".lock.json")
    pairs = choose(root, read(lock))
    if len(pairs) % 2 or len({r["group_id"] for pair in pairs for r in pair}) != 2 * len(pairs):
        raise ValueError("Expected disjoint source groups")
    table, inputs = [], {}
    for name in args.models:
        model = cfg["models"][name]
        spec = dict(
            model=model,
            device=args.device,
            runtime=cfg["runtime"],
            seed=cfg["seed"],
            lock=digest(lock),
            protocol=[
                digest(m.__file__)
                for m in (edge_pairs, edge_validation, edge_position, requested_line)
            ],
        )
        protocol = dict(
            spec,
            routes=[digest(m.__file__) for m in (free_routes, stop_routes)],
            runner=digest(__file__),
        )
        ctx = None
        records, endpoints = [], []
        for i, pair in enumerate(pairs):
            path = args.output / name / f"{i:03d}.json"
            if path.exists():
                entry = read(path)
                if entry["protocol"] != protocol:
                    raise ValueError("Stale cache attribution")
                outcome = entry["item"]
            elif args.cached:
                raise FileNotFoundError(path)
            else:
                if ctx is None:
                    ctx = line_context(model, cfg["runtime"], args.device)
                    if any(p.requires_grad for p in ctx.model.parameters()):
                        raise ValueError("Expected frozen decoder")
                outcome = observe(ctx, root, pair, pairs[i ^ 1])
                save(path, dict(protocol=protocol, item=outcome))
            inputs[str(path)] = digest(path)
            records.append(outcome)
            if args.requests:
                reference = args.requests / name / path.name
                sample = read(reference)
                if sample["provenance"] != spec:
                    raise ValueError("Mismatched endpoint protocol")
                inputs[str(reference)] = digest(reference)
                endpoints.append(sample["item"])
            if i % 4 == 0:
                print(name, i + 1, "of", len(pairs), flush=True)
        table.extend(summarize(records, pairs, name, endpoints or None))
        del ctx
        gc.collect()
        if not args.cached and args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    path = args.output / ("paired.csv" if args.requests else "effects.csv")
    with path.open("w", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    save(
        path.with_suffix(".inputs.json"),
        dict(
            inputs=inputs,
            output_sha256=digest(path),
            bootstrap=dict(seed=20261227, draws=10000, unit="two pairs sharing donors"),
        ),
    )


if __name__ == "__main__":
    main()

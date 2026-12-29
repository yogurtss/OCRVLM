#!/usr/bin/env python3
"""Separate the copied row's identity, its location and the effect of generating its first ID."""

import argparse
import csv
import gc
from pathlib import Path

from PIL import Image
import torch

from run_hncd_config import load_config

from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, read, save
from ocr_mech.data import edge_pairs, edge_position, edge_validation
from ocr_mech.experiments import requested_line
from ocr_mech.metrics.row_identity import summarize
from ocr_mech.tracing import row_identity, free_routes, stop_routes


def observe(ctx, root, pair, donor):
    strips = []
    for row in (*pair, *donor):
        with Image.open(root / row["image"]) as im:
            strips.append(edge_pairs.line_strip(im))
    target = requested_line.scenes(*strips[:2])
    donors = requested_line.scenes(*strips[2:])
    trials = {
        key: row_identity.generate(ctx, target[i], target[1 - i], donors[i])
        for i, key in enumerate(requested_line.ORDERS)
    }
    return dict(ids=[r["sample_id"] for r in (*pair, *donor)], trials=trials)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--models", nargs="+", default=["paddle18", "paddle16", "ovis"])
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--transfer", action="store_true")
    p.add_argument("--cached", action="store_true")
    args = p.parse_args()
    cfg = load_config(args.config)
    root = Path(cfg["bench_root"])
    torch.manual_seed(cfg["seed"])
    if args.transfer:
        name, choose = "line_transfer", edge_position.transfer_pairs
    else:
        name, choose = "evidence_lines", edge_validation.validation_pairs
    lock = Path("configs/datasets") / (name + ".lock.json")
    pairs = choose(root, read(lock))
    if len(pairs) % 2 or len({r["group_id"] for pair in pairs for r in pair}) != 2 * len(pairs):
        raise ValueError("Expected disjoint file blocks")
    table, inputs = [], {}
    for key in args.models:
        spec = cfg["models"][key]
        protocol = dict(
            model=spec,
            device=args.device,
            seed=cfg["seed"],
            runtime=cfg["runtime"],
            lock=digest(lock),
            driver=digest(__file__),
            modules=[
                digest(m.__file__)
                for m in (
                    edge_pairs,
                    edge_position,
                    edge_validation,
                    requested_line,
                    row_identity,
                    free_routes,
                    stop_routes,
                )
            ],
        )
        ctx = None
        records = []
        for i, pair in enumerate(pairs):
            path = args.output / key / f"{i:03d}.json"
            if path.exists():
                data = read(path)
                if data["protocol"] != protocol:
                    raise ValueError("Changed row-identity intervention")
                item = data["item"]
            elif args.cached:
                raise FileNotFoundError(path)
            else:
                if ctx is None:
                    ctx = line_context(spec, cfg["runtime"], args.device)
                    if any(p.requires_grad for p in ctx.model.parameters()):
                        raise ValueError("Require a frozen model")
                item = observe(ctx, root, pair, pairs[i ^ 1])
                save(path, dict(protocol=protocol, item=item))
            inputs[str(path)] = digest(path)
            records.append(item)
            if not i % 4:
                print(key, i + 1, "of", len(pairs), flush=True)
        table.extend(summarize(records, pairs, key))
        del ctx
        gc.collect()
        if not args.cached and args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    out = args.output / "effects.csv"
    with out.open("w", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    save(
        out.with_suffix(".inputs.json"),
        dict(
            inputs=inputs,
            output_sha256=digest(out),
            bootstrap=dict(seed=20261227, draws=10000, unit="two pairs with both orders per pair"),
        ),
    )
    print(len(table), "outcomes saved")


if __name__ == "__main__":
    main()

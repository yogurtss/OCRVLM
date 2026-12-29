#!/usr/bin/env python3
"""Estimate on 48 fixed development pairs, then replay the direction on 32 other pairs."""

import argparse
import csv
import gc
from hashlib import sha256
from pathlib import Path

import torch

from run_hncd_config import load_config
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, read, save
from ocr_mech.data.edge_pairs import choose_pairs
from ocr_mech.data.edge_validation import validation_pairs
from ocr_mech.experiments.prompt_transfer import estimate, test_pair
from ocr_mech.metrics.prompt_transfer import report

ROOT = Path(__file__).resolve().parents[1]


def fetch(source, model, pairs, cfg):
    values, hashes = [], []
    for index, (a, b) in enumerate(pairs):
        path = source / model / f"{index:03d}.json"
        record = read(path)
        if record["provenance"]["model"] != cfg["models"][model]:
            raise ValueError("Changed source model")
        item = record["item"]
        if (item["target"], item["donor"]) != (a["sample_id"], b["sample_id"]):
            raise ValueError("Mismatched trajectory")
        values.append(item)
        hashes.append(digest(path))
    return values, sha256("".join(hashes).encode()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "configs/server.yaml")
    p.add_argument("--development", type=Path, required=True)
    p.add_argument("--validation", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--models", nargs="+", default=["paddle18", "paddle16", "ovis"])
    p.add_argument("--fit", type=int, default=48)
    p.add_argument("--limit", type=int, default=32)
    p.add_argument("--cached", action="store_true")
    args = p.parse_args()
    if not (1 <= args.fit <= 48 and 1 <= args.limit <= 32):
        p.error("Expected at most 48 development and 32 validation pairs")
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    root = Path(cfg["bench_root"])
    dev = choose_pairs(root)[: args.fit]
    valid = validation_pairs(root, read(ROOT / "configs/datasets/evidence_lines.lock.json"))[
        : args.limit
    ]
    for field in ("sample_id", "pixel_sha256"):
        if {r[field] for pair in dev for r in pair} & {r[field] for pair in valid for r in pair}:
            raise ValueError("Development and validation overlap")
    protocol = {
        name: digest(ROOT / "src/ocr_mech" / name)
        for name in (
            "data/edge_pairs.py", "data/edge_validation.py", "interventions/isolated_line.py",
            "tracing/stop_probe.py", "tracing/stop_routes.py",
            "tracing/prompt_transfer.py", "experiments/prompt_transfer.py",
        )
    }
    summaries = []
    for model in args.models:
        spec = cfg["models"][model]
        develop, source_dev = fetch(args.development, model, dev, cfg)
        test, source_test = fetch(args.validation, model, valid, cfg)
        info = dict(
            fit=source_dev, model=spec, protocol=protocol, runtime=cfg["runtime"],
            device=args.device, seed=cfg["seed"],
        )
        folder = args.output / model
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"contrast_{len(dev)}.pt"
        context = None

        def load():
            nonlocal context
            if context is None:
                context = line_context(spec, cfg["runtime"], args.device)
                if any(x.requires_grad for x in context.model.parameters()):
                    raise ValueError("Expected frozen parameters")
            return context

        if path.exists():
            record = torch.load(path, weights_only=True, map_location="cpu" if args.cached else args.device)
            if record["provenance"] != info:
                raise ValueError("Stale development contrast")
            fit = record["fit"]
            del record
        elif args.cached:
            raise FileNotFoundError(path)
        else:
            fit = estimate(load(), root, dev, develop)
            torch.save(dict(provenance=info, fit=fit), path.with_suffix(".part"))
            path.with_suffix(".part").replace(path)
        provenance = dict(info, contrast=digest(path), cases=source_test)
        print(model, "prefix check", fit["prefix_error"], "bias", fit["bias"], flush=True)
        results = []
        for i, (pair, item) in enumerate(zip(valid, test, strict=True)):
            path = folder / f"{i:03d}.json"
            if path.exists():
                value = read(path)
                if value["provenance"] != provenance:
                    raise ValueError("Stale validation results")
                output = value["item"]
            elif args.cached:
                raise FileNotFoundError(path)
            else:
                output = test_pair(load(), root, pair, item, fit)
                save(path, dict(provenance=provenance, item=output))
            results.append(output)
            if i % 4 == 0:
                print(model, i + 1, "of", len(valid), flush=True)
        summaries.extend(report(model, results, valid, fit["bias"]))
        del fit, context
        gc.collect()
        torch.cuda.empty_cache()
    with (args.output / f"effects_{len(valid)}.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=dict.fromkeys(k for row in summaries for k in row), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(summaries)


if __name__ == "__main__":
    main()

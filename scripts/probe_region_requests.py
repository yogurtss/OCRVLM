#!/usr/bin/env python3
"""Evaluate the supported region or spotting interface on both orders of the same lines."""

import argparse
import csv
import gc
from pathlib import Path

import torch
from PIL import Image

from run_hncd_config import load_config
from ocr_mech.adapters import region_ocr
from ocr_mech.adapters.benchmark import BenchmarkModel
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, read, save
from ocr_mech.data import edge_pairs, edge_position, edge_validation
from ocr_mech.experiments import requested_line
from ocr_mech.metrics.region_requests import summarize


def probe(adapter, ctx, root, spec, pair):
    with Image.open(root / pair[0]["image"]) as a, Image.open(root / pair[1]["image"]) as b:
        scenes = requested_line.scenes(edge_pairs.line_strip(a), edge_pairs.line_strip(b))
    results = region_ocr.recognize(
        adapter,
        ctx,
        [row[0] for row in scenes],
        region_ocr.template_for(spec),
        ("top", "bottom"),
        160,
    )
    return dict(
        ids=[r["sample_id"] for r in pair],
        trials=dict(zip(requested_line.ORDERS, results, strict=True)),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--requests", type=Path, help="Pair with outputs of probe_requested_line.py")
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
    results, inputs = [], {}
    for name in args.models:
        spec = cfg["models"][name]
        info = dict(
            model=spec,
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
            info,
            prompt=region_ocr.template_for(spec),
            region=[digest(region_ocr.__file__), digest(__file__)],
        )
        adapter = ctx = None
        regions, requests = [], []
        for i, pair in enumerate(pairs):
            path = args.output / name / f"{i:03d}.json"
            if path.is_file():
                checkpoint = read(path)
                if checkpoint["provenance"] != protocol:
                    raise ValueError("Stale region trial")
                outcome = checkpoint["item"]
            elif args.cached:
                raise FileNotFoundError(path)
            else:
                if adapter is None:
                    adapter = BenchmarkModel(spec, cfg["runtime"], args.device)
                    if any(param.requires_grad for param in adapter.model.parameters()):
                        raise ValueError("Expected a frozen model")
                    ctx = line_context(spec, cfg["runtime"], args.device, adapter=adapter)
                outcome = probe(adapter, ctx, root, spec, pair)
                save(path, dict(provenance=protocol, item=outcome))
            regions.append(outcome)
            inputs[str(path)] = digest(path)
            if args.requests:
                other = args.requests / name / path.name
                data = read(other)
                if data["provenance"] != info:
                    raise ValueError("Matched requests need identical model, device and pairs")
                requests.append(data["item"])
                inputs[str(other)] = digest(other)
            if i % 4 == 0:
                print(name, i + 1, "of", len(pairs), flush=True)
        if requests:
            results.extend(summarize(pairs, requests, regions, name))
        del ctx, adapter
        gc.collect()
        if not args.cached and args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    if results:
        path = args.output / "region_results.csv"
        with path.open("w", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(results[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(results)
        save(path.with_suffix(".inputs.json"), dict(inputs=inputs, output_sha256=digest(path)))


if __name__ == "__main__":
    main()

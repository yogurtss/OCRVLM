#!/usr/bin/env python3
"""Can a one-token instruction choose which of two complete lines to transcribe?"""

import argparse
import csv
import gc
from pathlib import Path

import torch

from run_hncd_config import load_config
from ocr_mech.adapters.benchmark import BenchmarkModel
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, read, save
from ocr_mech.data import edge_pairs, edge_validation, edge_position
from ocr_mech.experiments import requested_line
from ocr_mech.metrics.requested_line import summarize

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--output", type=Path, required=True)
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
    lock = ROOT / "configs/datasets" / (dataset + ".lock.json")
    pairs = choose(root, read(lock))
    table = []
    for name in args.models:
        cfg_model = cfg["models"][name]
        spec = dict(
            model=cfg_model,
            device=args.device,
            runtime=cfg["runtime"],
            seed=cfg["seed"],
            lock=digest(lock),
            protocol=[
                digest(m.__file__)
                for m in (edge_pairs, edge_validation, edge_position, requested_line)
            ],
        )
        context = adapter = None
        records = []
        for i, (a, b) in enumerate(pairs):
            path = args.output / name / f"{i:03d}.json"
            if path.exists():
                checkpoint = read(path)
                if checkpoint["provenance"] != spec:
                    raise ValueError(f"Stale matched-prompt study at {path}")
                result = checkpoint["item"]
            elif args.cached:
                raise FileNotFoundError(path)
            else:
                if adapter is None:
                    adapter = BenchmarkModel(cfg_model, cfg["runtime"], args.device)
                    if any(t.requires_grad for t in adapter.model.parameters()):
                        raise RuntimeError("Expected a frozen model")
                    context = line_context(cfg_model, cfg["runtime"], args.device, adapter=adapter)
                result = requested_line.run_pair(adapter, context, root, a, b)
                save(path, dict(provenance=spec, item=result))
            records.append(result)
            if i % 4 == 0:
                print(name, i + 1, "of", len(pairs), flush=True)
        table.extend(summarize(records, pairs, name))
        del context, adapter
        gc.collect()
        if not args.cached and args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    with (args.output / "effects_32.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)


if __name__ == "__main__":
    main()

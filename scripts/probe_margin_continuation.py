#!/usr/bin/env python3
"""Test location-specific evidence for later tokens in two actual transferred margins."""

from __future__ import annotations

import argparse
from collections import defaultdict
import gc
from hashlib import sha256
from pathlib import Path

import torch

import probe_margin_exchange as experiment
from run_hncd_config import load_config
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, read, save
from ocr_mech.data import margin_exchange, margin_halves
from ocr_mech.metrics import margin_continuation as metrics
from ocr_mech.report.evidence_tables import MODELS, write_table
from ocr_mech.tracing import margin_continuation as trace


def prepare(args, bench, inputs):
    result = {}
    for split, suite in (("test", "hwdb_test8"), ("recheck", "hwdb_recheck")):
        pairs, rows, _, labels = experiment.prepare(args, bench, split, suite, inputs)
        if len(pairs) != {"test": 32, "recheck": 23}[split]:
            raise ValueError("Different margin pairs")
        result[split] = pairs[:args.limit_pairs], rows, labels
    return result


def evaluate(args, cfg, bench, model, data, inputs):
    common = dict(
        seed=cfg["seed"], model=cfg["models"][model], runtime=cfg["runtime"], device=args.device,
        driver=digest(__file__), code=[
            digest(module.__file__) for module in (margin_exchange, margin_halves, trace, experiment)
        ],
    )
    ctx = None
    for split, (pairs, rows, labels) in data.items():
        by_side = defaultdict(list)
        for i, pair in enumerate(pairs):
            items = []
            for host, source in (pair, pair[::-1]):
                texts = (labels[host.index], labels[host.neighbor], labels[source.neighbor])
                path = args.output / split / model / (host.key + ".json")
                sig = dict(
                    common, host=host.state(), source=source.state(),
                    pixels=[rows[r.key]["pixel_sha256"] for r in (host, source)],
                    labels=[sha256(t.encode()).hexdigest() for t in texts],
                )
                if not args.cached and not path.exists():
                    if ctx is None:
                        ctx = line_context(cfg["models"][model], cfg["runtime"], args.device)
                        if ctx.model.training or any(p.requires_grad for p in ctx.model.parameters()):
                            raise ValueError("Expected a frozen recognizer")
                    views = margin_halves.crossed(
                        experiment.read_image(bench, rows[host.key]), host,
                        experiment.read_image(bench, rows[source.key]), source,
                    )
                    item = trace.measure(ctx, views, *texts, host.side)
                    save(path, dict(protocol=sig, item=item))
                obj = read(path)
                if sig != obj["protocol"]:
                    raise ValueError(f"Unexpected margin or history at {path}")
                inputs[str(path)] = digest(path)
                items.append(obj["item"])
            for side in ("all", pair[0].side):
                by_side[side].append(items)
            if i % 5 == 0 or i == len(pairs) - 1:
                print(split, model, i + 1, "of", len(pairs), flush=True)
        for side, trials in by_side.items():
            histories = ("ordered", "isolated") if side == "below" else ("ordered",)
            for history in histories:
                for r in metrics.summarize(trials, history):
                    yield dict(split=split, model=model, side=side, **r)
    del ctx
    gc.collect()
    if args.device.startswith("cuda") and not args.cached:
        torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--alignment", type=Path, required=True)
    p.add_argument("--models", choices=MODELS, nargs="+", default=MODELS)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--limit-pairs", type=int, help="For implementation checks in another folder")
    p.add_argument("--cached", action="store_true")
    args = p.parse_args()
    if args.limit_pairs is not None and args.limit_pairs < 1:
        p.error("Invalid pair count")
    cfg = load_config(args.config)
    bench = Path(cfg["bench_root"])
    torch.manual_seed(cfg["seed"])
    inputs = {str(args.source): digest(args.source), "metrics": digest(metrics.__file__)}
    data = prepare(args, bench, inputs)
    out = args.output / ("effects.csv" if args.limit_pairs is None else "pilot.csv")
    values = (rec for m in args.models for rec in evaluate(args, cfg, bench, m, data, inputs))
    print(write_table(values, out), "contrasts")
    save(out.with_suffix(".inputs.json"), dict(inputs=inputs, output_sha256=digest(out)))


if __name__ == "__main__":
    main()

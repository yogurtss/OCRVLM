#!/usr/bin/env python3
"""Read a row identified by a non-ordinal tag and cross only the tags between images."""

from __future__ import annotations

import argparse
import csv
import gc
from pathlib import Path

from PIL import Image
import torch

from run_hncd_config import load_config
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, read, save
from ocr_mech.data import edge_pairs, edge_validation, edge_position
from ocr_mech.experiments import requested_line
from ocr_mech.interventions import tagged_lines
from ocr_mech.metrics.line_identifiers import summarize
from ocr_mech.tracing import free_routes, line_identifiers, stop_probe, stop_routes


def select(root, group):
    if group == "pilot":
        return edge_pairs.choose_pairs(root)[:2], "47", "development"
    name, select_pairs, digits = (
        ("line_transfer", edge_position.transfer_pairs, "38")
        if group == "transfer"
        else ("evidence_lines", edge_validation.validation_pairs, "47")
    )
    file = Path("configs/datasets") / (name + ".lock.json")
    return select_pairs(root, read(file)), digits, digest(file)


def assemble(root, pair):
    lines = []
    for row in pair:
        with Image.open(root / row["image"]) as im:
            lines.append(edge_pairs.line_strip(im))
    return requested_line.scenes(*lines)


@torch.inference_mode()
def execute(ctx, bench, pair, font, labels):
    trials = {}
    for order, scene in zip(requested_line.ORDERS, assemble(bench, pair), strict=True):
        trials[order] = line_identifiers.probe(ctx, scene[0], labels, font)
    return dict(ids=[r["sample_id"] for r in pair], trials=trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--models", nargs="+", default=["paddle18", "paddle16", "ovis"])
    parser.add_argument("--group", choices=("pilot", "validation", "transfer"), required=True)
    parser.add_argument(
        "--font",
        type=Path,
        default=Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cached", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    root = Path(cfg["bench_root"])
    pairs, digits, lock = select(root, args.group)
    labels = tagged_lines.tags(digits)
    torch.manual_seed(cfg["seed"])
    identity = dict(
        roster=lock,
        group=args.group,
        labels=list(labels),
        font=digest(args.font),
        device=args.device,
        seed=cfg["seed"],
        runtime=cfg["runtime"],
        driver=digest(__file__),
        modules={
            m.__name__: digest(m.__file__)
            for m in (
                edge_pairs,
                edge_position,
                edge_validation,
                requested_line,
                tagged_lines,
                free_routes,
                line_identifiers,
                stop_probe,
                stop_routes,
            )
        },
    )
    scores, inputs = [], {}
    for m in args.models:
        spec = cfg["models"][m]
        records = []
        ctx = None
        for i, pair in enumerate(pairs):
            signature = dict(identity, model=spec, pixels=[r["pixel_sha256"] for r in pair])
            path = args.output / m / f"{i:03d}.json"
            if not path.is_file() and not args.cached:
                if ctx is None:
                    ctx = line_context(spec, cfg["runtime"], args.device)
                item = execute(ctx, root, pair, args.font, labels)
                save(path, dict(protocol=signature, item=item))
            data = read(path)
            if data["protocol"] != signature:
                raise ValueError(f"Different inputs at {path}")
            inputs[str(path)] = digest(path)
            records.append(data["item"])
            if not args.cached and (i % 4 == 0 or i == len(pairs) - 1):
                print(m, i + 1, "of", len(pairs), flush=True)
        del ctx
        gc.collect()
        if args.device.startswith("cuda") and not args.cached:
            torch.cuda.empty_cache()
        scores.extend(summarize(records, pairs, m, labels))
    with (args.output / "effects.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(scores[0]))
        writer.writeheader()
        writer.writerows(scores)
    save(args.output / "inputs.json", inputs)
    print(len(scores), "comparisons")


if __name__ == "__main__":
    main()

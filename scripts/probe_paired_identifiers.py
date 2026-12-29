#!/usr/bin/env python3
"""Run spatial identifier swaps and matched controls on registered handwritten pairs."""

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
from ocr_mech.data.server import read_rows
from ocr_mech.data.single_reader import pixel_hash
from ocr_mech.interventions import tagged_lines
from ocr_mech.metrics import paired_identifiers as metrics
from ocr_mech.tracing import (
    free_routes,
    line_identifiers,
    paired_identifiers,
    stop_probe,
    stop_routes,
)


def run(args):
    cfg = load_config(args.config)
    bench = Path(cfg["bench_root"])
    manifest = bench / "double_rows/double_merged.jsonl"
    frozen = read("configs/datasets/double_rows.lock.json")["double_merged"]
    rows = read_rows(manifest)
    if digest(manifest) != frozen["sha256"] or len(rows) != frozen["n"]:
        raise ValueError("Mismatched pair roster")
    labels = tagged_lines.tags("69")
    torch.manual_seed(cfg["seed"])
    identity = dict(
        roster=digest(manifest),
        font=digest(args.font),
        labels=list(labels),
        runtime=cfg["runtime"],
        device=args.device,
        seed=cfg["seed"],
        driver=digest(__file__),
        modules={
            module.__name__: digest(module.__file__)
            for module in (
                tagged_lines,
                free_routes,
                line_identifiers,
                paired_identifiers,
                stop_probe,
                stop_routes,
            )
        },
    )
    scores, sources = [], {"metrics": digest(metrics.__file__)}
    for name in args.models:
        model = cfg["models"][name]
        context, items = None, []
        for i, row in enumerate(rows):
            key = row["sample_id"]
            sig = dict(identity, model=model, pixel=row["pixel_sha256"])
            output = args.output / name / f"{i:03d}.json"
            if not output.is_file() and not args.cached:
                with Image.open(bench / row["image"]) as raw:
                    if pixel_hash(raw) != row["pixel_sha256"]:
                        raise ValueError(f"Unexpected pixels for {key}")
                    image = raw.convert("RGB")
                if context is None:
                    context = line_context(model, cfg["runtime"], args.device)
                trial = paired_identifiers.run(context, image, labels, args.font)
                save(output, dict(protocol=sig, item=dict(id=key, **trial)))
            record = read(output)
            if record["protocol"] != sig or record["item"]["id"] != key:
                raise ValueError(f"Unexpected pair data in {output}")
            sources[str(output)] = digest(output)
            items.append(record["item"])
            if not args.cached and (i % 5 == 0 or i == len(rows) - 1):
                print(name, i + 1, "of", len(rows), flush=True)
        del context
        gc.collect()
        if args.device.startswith("cuda") and not args.cached:
            torch.cuda.empty_cache()
        scores.extend(metrics.summarize(items, rows, labels, name))
    with (args.output / "effects.csv").open("w", encoding="utf8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(scores[0]))
        writer.writeheader()
        writer.writerows(scores)
    save(args.output / "inputs.json", sources)
    print(len(scores), "results")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--models", nargs="+", default=["paddle18", "paddle16", "ovis"])
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--font",
        default=Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"),
        type=Path,
    )
    parser.add_argument("--cached", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()

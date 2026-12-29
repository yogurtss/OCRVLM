#!/usr/bin/env python3
"""Verify the upper/lower contrast and cache mediation on real registered crops."""

import argparse
import csv
import gc
from dataclasses import asdict
from pathlib import Path

import torch
from PIL import Image

from run_hncd_config import load_config
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, read, save
from ocr_mech.data import natural_edges as data
from ocr_mech.metrics.natural_edges import summarize
from ocr_mech.tracing import natural_edges, stop_routes, stop_probe

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--suites", choices=list(data.SPLITS), nargs="+", default=list(data.SPLITS))
    p.add_argument("--alignment", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--models", nargs="+", default=["paddle18", "paddle16", "ovis"])
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--cached", action="store_true")
    args = p.parse_args()
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    root = Path(cfg["bench_root"])
    samples = {
        k: data.eligible(k, root, args.alignment, ROOT / "configs/datasets") for k in args.suites
    }
    specs = dict(
        device=args.device,
        runtime=cfg["runtime"],
        seed=cfg["seed"],
        protocol=[digest(m.__file__) for m in (data, natural_edges, stop_probe, stop_routes)],
        geometry=digest(ROOT / "src/ocr_mech/interventions/center_strip.py"),
    )
    for suite, (counts, _) in samples.items():
        print(suite, counts, flush=True)
    out = []
    for name in args.models:
        model = cfg["models"][name]
        ctx = None
        for suite, (counts, batch) in samples.items():
            records = []
            for i, (row, band, registration) in enumerate(batch):
                sample = row["sample_id"]
                spec = dict(
                    specs,
                    model=model,
                    suite=suite,
                    registration=registration,
                    mask=asdict(band),
                    pixels=row["pixel_sha256"],
                    sample=sample,
                )
                path = args.output / name / f"{sample}.json"
                if path.exists():
                    cached = read(path)
                    if cached["provenance"] != spec:
                        raise ValueError(f"Stale edge result at {path}")
                    item = cached["record"]
                elif args.cached:
                    raise FileNotFoundError(path)
                else:
                    if ctx is None:
                        ctx = line_context(model, cfg["runtime"], args.device)
                        if any(p.requires_grad for p in ctx.model.parameters()):
                            raise RuntimeError("Models must be frozen")
                    with Image.open(root / row["image"]) as image:
                        views = data.conditions(image, band)
                    result = natural_edges.measure(ctx, views, row["gt"])
                    item = dict(result, sample_id=sample, group=row["group_id"])
                    save(path, dict(provenance=spec, record=item))
                if item["sample_id"] != sample or item["group"] != row["group_id"]:
                    raise ValueError("Wrong group or sample")
                records.append(item)
                if i % 10 == 0:
                    print(name, suite, i + 1, "of", len(batch), flush=True)
            out.extend(summarize(records, name, suite, counts))
        del ctx
        gc.collect()
        if not args.cached and args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    with (args.output / "effects.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=dict.fromkeys(k for r in out for k in r), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(out)


if __name__ == "__main__":
    main()

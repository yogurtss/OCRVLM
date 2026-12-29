#!/usr/bin/env python3
"""Place each projected edge update on either side of the same OCR crop."""

import argparse
from dataclasses import asdict
import gc
from pathlib import Path

from PIL import Image
import torch

from run_hncd_config import load_config
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, read, save
from ocr_mech.data import natural_edges as data
from ocr_mech.interventions import center_strip
from ocr_mech.metrics import edge_location as metrics
from ocr_mech.report.evidence_tables import MODELS, write_table
from ocr_mech.tracing import edge_location, natural_edges, stop_probe, stop_routes

ROOT = Path(__file__).resolve().parents[1]


def collect(args, cfg, ctx, model, suite, images, inputs):
    for i, (row, band, reg) in enumerate(images):
        key = row["sample_id"]
        if key != Path(key).name:
            raise ValueError("Unsafe sample name")
        origin = args.reference / model / (key + ".json")
        previous = read(origin)
        expected = dict(
            model=cfg["models"][model], runtime=cfg["runtime"], seed=cfg["seed"],
            suite=suite, mask=asdict(band), pixels=row["pixel_sha256"], registration=reg,
            device=args.device, sample=key, geometry=digest(center_strip.__file__),
            protocol=[digest(m.__file__) for m in (data, natural_edges, stop_probe, stop_routes)],
        )
        if expected != previous["provenance"] or previous["record"]["group"] != row["group_id"]:
            raise ValueError(f"Different natural-edge inputs at {origin}")
        inputs[str(origin)] = digest(origin)
        path = args.output / model / origin.name
        protocol = dict(
            reference=inputs[str(origin)], driver=digest(__file__),
            tracing=digest(edge_location.__file__),
        )
        if not path.exists():
            if ctx is None:
                raise FileNotFoundError(path)
            with Image.open(Path(cfg["bench_root"]) / row["image"]) as im:
                obs = edge_location.measure(
                    ctx, data.conditions(im, band), row["gt"], previous["record"]
                )
            save(path, dict(protocol=protocol, observations=obs))
        saved = read(path)
        if saved["protocol"] != protocol:
            raise ValueError("Changed projection experiment")
        inputs[str(path)] = digest(path)
        if not i % 10:
            print(model, suite, i + 1, "of", len(images), flush=True)
        yield dict(sample=key, group=row["group_id"], observations=saved["observations"])


def run(args, inputs):
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    selected = {}
    for suite in data.SPLITS:
        _, subset = data.eligible(
            suite, Path(cfg["bench_root"]), args.alignment, ROOT / "configs/datasets"
        )
        selected[suite] = subset[:args.limit]
    if len(set(args.models)) != len(args.models):
        raise ValueError("Repeated model")
    for model in args.models:
        ctx = None
        if not args.cached:
            ctx = line_context(cfg["models"][model], cfg["runtime"], args.device)
            if ctx.model.training or any(p.requires_grad for p in ctx.model.parameters()):
                raise ValueError("Requires frozen model in evaluation mode")
        for suite, samples in selected.items():
            records = list(collect(args, cfg, ctx, model, suite, samples, inputs))
            yield from metrics.summarize(records, suite, model)
        del ctx
        gc.collect()
        if not args.cached and args.device.startswith("cuda"):
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/server.yaml")
    parser.add_argument("--models", choices=MODELS, nargs="+", default=MODELS)
    parser.add_argument("--alignment", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cached", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("Expected a positive limit")
    dest = args.output / ("pilot.csv" if args.limit else "effects.csv")
    inputs = {str(p): digest(p) for p in (__file__, args.config, metrics.__file__)}
    print(write_table(run(args, inputs), dest), "paired effects")
    save(dest.with_suffix(".inputs.json"), dict(inputs=inputs, output=digest(dest)))

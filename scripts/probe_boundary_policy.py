#!/usr/bin/env python3
"""Can a different opening and a stop signal alone suppress reading into the margins?"""

import argparse
from dataclasses import asdict
import gc
from pathlib import Path

from PIL import Image
import torch

from run_hncd_config import load_config
from score_line_overlap import load_ink
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, read, save
from ocr_mech.data import natural_edges
from ocr_mech.interventions import center_strip
from ocr_mech.metrics import boundary_policy as metrics
from ocr_mech.report.evidence_tables import MODELS, write_table
from ocr_mech.tracing import boundary_policy, free_routes, stop_probe, stop_routes

ROOT = Path(__file__).resolve().parents[1]


def collect(args, cfg, cases, model, inputs):
    traces = {}
    reader = None
    root = Path(cfg["bench_root"])
    runtime = cfg["runtime"]
    code = [boundary_policy, free_routes, stop_probe, stop_routes, natural_edges, center_strip]
    details = dict(
        device=args.device, seed=cfg["seed"], runtime=runtime, model=cfg["models"][model],
        limit=160, driver=digest(__file__), code=[digest(m.__file__) for m in code],
    )
    for suite, samples in cases.items():
        entries = {}
        for i, (row, band, registration) in enumerate(samples):
            key = row["sample_id"]
            if key in entries or Path(key).name != key:
                raise ValueError("Invalid or repeated ID")
            path = args.output / suite / model / (key + ".json")
            spec = dict(
                details, mask=asdict(band), registration=registration,
                suite=suite, pixels=row["pixel_sha256"], sample=key,
            )
            if not path.is_file() and not args.cached:
                if reader is None:
                    reader = line_context(details["model"], runtime, args.device)
                    if reader.model.training or any(p.requires_grad for p in reader.model.parameters()):
                        raise ValueError("Frozen evaluation only")
                with Image.open(root / row["image"]) as im:
                    views = natural_edges.conditions(im, band)
                out = boundary_policy.generate(reader, views, limit=details["limit"])
                save(path, dict(protocol=spec, item=out))
            saved = read(path)
            if saved["protocol"] != spec:
                raise ValueError(f"Changed decoder or image for {path}")
            entries[key] = saved["item"]
            inputs[str(path)] = digest(path)
            if not i % 5:
                print(suite, model, i + 1, "of", len(samples), flush=True)
        traces[suite] = entries
    return traces


def run(args):
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    cases = {}
    for suite in args.suites:
        _, images = natural_edges.eligible(
            suite, Path(cfg["bench_root"]), args.alignment, ROOT / "configs/datasets"
        )
        cases[suite] = images[:args.limit]
    inputs = {p: digest(p) for p in (__file__, metrics.__file__)}
    records = {}
    for name in args.models:
        records[name] = collect(args, cfg, cases, name, inputs)
        gc.collect()
        if not args.cached and args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    sources = {}
    results = []
    for suite, samples in cases.items():
        split = natural_edges.SPLITS[suite][0]
        if split not in sources:
            source = getattr(args, split)
            sources[split] = load_ink(args.alignment, split, source, inputs)
        links, labels = sources[split]
        subset = [r for r, _, _ in samples]
        for name, traces in records.items():
            for r in metrics.summarize(subset, traces[suite], links, labels):
                results.append(dict(suite=suite, model=name, **r))
    dest = args.output / ("pilot.csv" if args.limit else "effects.csv")
    print(write_table(results, dest), "boundary comparisons")
    save(dest.with_suffix(".inputs.json"), dict(inputs=inputs, output_sha256=digest(dest)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "configs/server.yaml")
    p.add_argument("--alignment", type=Path, required=True)
    p.add_argument("--validation", type=Path, required=True)
    p.add_argument("--test", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--models", choices=MODELS, nargs="+", default=MODELS)
    p.add_argument("--suites", choices=natural_edges.SPLITS, nargs="+", default=list(natural_edges.SPLITS))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--limit", type=int)
    p.add_argument("--cached", action="store_true")
    args = p.parse_args()
    if args.limit is not None and args.limit <= 0:
        p.error("--limit must be positive")
    run(args)

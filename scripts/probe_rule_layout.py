#!/usr/bin/env python3
"""Test the effect of cell boundaries with unchanged text pixels and matched ink."""

import argparse
import gc
from pathlib import Path

import torch
from PIL import Image, ImageFont

from run_hncd_config import load_config
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, read, save
from ocr_mech.data import rule_layout as design
from ocr_mech.data.server import read_rows
from ocr_mech.data.single_reader import pixel_hash
from ocr_mech.interventions import cell_grid
from ocr_mech.metrics import rule_layout as metrics
from ocr_mech.report.evidence_tables import write_table
from ocr_mech.tracing import rule_layout, stop_probe


def selected(bench, source):
    if digest(source) != read("configs/datasets/evidence_lines.lock.json")["manifests"]["vis_followup"]:
        raise ValueError("Changed cohort")
    seen = set()
    for row in read_rows(source):
        with Image.open(bench / row["image"]) as image:
            if row["group_id"] in seen or pixel_hash(image) != row["pixel_sha256"]:
                raise ValueError("Repeated document or different pixels")
            seen.add(row["group_id"])
            result = design.choose(image, row["gt"])
            if result:
                text, edges = result
                yield row["sample_id"], image.convert("RGB"), text, edges


def experiment(args, cfg):
    font = ImageFont.truetype(args.font, 44)
    bench = Path(cfg["bench_root"])
    source = bench / "evidence_lines/vis_followup.jsonl"
    cohort = list(selected(bench, source))
    if len(cohort) != 76:
        raise ValueError("Expected 76 regular-cell extracts")
    inputs = {"scoring": digest(metrics.__file__)}
    signature = dict(
        source=digest(source), font=digest(font.path),
        runtime=cfg["runtime"], device=args.device, seed=cfg["seed"],
        code=[digest(m.__file__) for m in (design, cell_grid, rule_layout, stop_probe)],
    )
    for model in args.models:
        ctx = None
        for form in ("hand", "typed"):
            rows = []
            for key, image, text, edges in cohort:
                cells = (
                    design.typed(text, font) if form == "typed" else design.handwriting(image, edges)
                )
                views = design.variants(cells)
                ref = text if form == "typed" else None
                path = args.output / model / form / f"{key}.json"
                sig = dict(
                    signature, id=key, model=cfg["models"][model], form=form, ref=ref,
                    pixels={k: pixel_hash(v) for k, v in views.items()},
                )
                if not path.exists() and not args.cached:
                    if ctx is None:
                        ctx = line_context(cfg["models"][model], cfg["runtime"], args.device)
                        if any(p.requires_grad for p in ctx.model.parameters()):
                            raise ValueError("Expected a frozen OCR model")
                    save(path, dict(protocol=sig, item=rule_layout.observe(ctx, views, ref)))
                trace = read(path)
                if trace["protocol"] != sig:
                    raise ValueError(f"Stale layout observation at {path}")
                inputs[str(path)] = digest(path)
                rows.append(metrics.score(trace["item"], ref))
                if len(rows) % 10 == 1:
                    print(model, form, len(rows), flush=True)
            for row in metrics.summarize(rows):
                yield dict(model=model, form=form, **row)
        del ctx
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    save(args.output / "inputs.json", inputs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--models", nargs="+", default=["paddle18", "paddle16", "ovis"])
    p.add_argument("--font", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cached", action="store_true")
    args = p.parse_args()
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    print(write_table(experiment(args, cfg), args.output / "effects.csv"), "effects")

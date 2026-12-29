#!/usr/bin/env python3
"""Replay a word-localized top-two probe on matched full line images."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import defaultdict
import gc
from pathlib import Path

from PIL import Image, ImageFont
import torch

import probe_glyph_calibration as calibration
from run_hncd_config import load_config
from ocr_mech.adapters import context_lines, context_paddle
from ocr_mech.config import digest, read, save
from ocr_mech.data import render
from ocr_mech.data.single_reader import pixel_hash
from ocr_mech.interventions import glyph_calibration, inplace_glyph, word_check, word_views
from ocr_mech.metrics import inplace_glyph as metrics
from ocr_mech.report.evidence_tables import MODELS, write_table


def run_model(cfg, args, model, pinned, inputs):
    reader = None
    corpus = Path(cfg["bench_root"])
    font = ImageFont.truetype(str(args.font), 80)
    code = [glyph_calibration, word_check, word_views, render, context_lines, context_paddle]
    common = dict(
        model=cfg["models"][model], runtime=cfg["runtime"], seed=cfg["seed"],
        font=digest(args.font), driver=digest(calibration.__file__),
        implementation=[digest(m.__file__) for m in code],
    )
    extra = dict(device=args.device, driver=digest(__file__), code=digest(inplace_glyph.__file__))
    for group in args.groups:
        folder, suites = calibration.SETS[group]
        ds = defaultdict(list)
        base, probes, observations = {}, {}, {}
        for suite in suites:
            rows, original, local = calibration.original(
                cfg, args.root / folder / suite, model, inputs
            )
            for j, row in enumerate(rows[:args.limit]):
                key = row["sample_id"]
                if key in base or Path(key).name != key:
                    raise ValueError("Overlapping or invalid ID")
                pred = original[key]
                path = args.calibration / suite / model / (key + ".json")
                fingerprint = digest(path)
                if fingerprint != pinned.get(str(path)):
                    raise ValueError(f"Unpinned observation {path}")
                with Image.open(corpus / row["image"]) as f:
                    image = f.convert("RGB")
                source = read(path)
                expected = dict(
                    common, weights=local, device=args.source_device, id=key, pixels=pixel_hash(image),
                    size=list(image.size), text=pred["pred"], ids=pred["token_ids"],
                    truncated=pred["at_limit"],
                )
                if expected != source["protocol"]:
                    raise ValueError(f"Different token history, pixels or runtime for {path}")
                item = source["item"]
                inputs[str(path)] = fingerprint
                dest = args.output / suite / model / (key + ".json")
                protocol = dict(extra, source=fingerprint, id=key)
                if not dest.exists() and not args.cached:
                    values = []
                    for proposal in item["candidates"]:
                        if "skipped" in proposal:
                            values.append(None)
                            continue
                        if reader is None:
                            reader = context_lines.line_context(
                                common["model"], common["runtime"], args.device
                            )
                            if reader.model.training or any(
                                p.requires_grad for p in reader.model.parameters()
                            ):
                                raise ValueError("Frozen model required")
                        values.append(inplace_glyph.observe(
                            reader, font, image, pred["pred"], pred["token_ids"], proposal
                        ))
                    save(dest, dict(protocol=protocol, items=values))
                check = read(dest)
                if check["protocol"] != protocol:
                    raise ValueError(f"Stale reading {dest}")
                inputs[str(dest)] = digest(dest)
                probes[key] = item
                observations[key] = check["items"]
                base[key] = pred
                ds[row["source"]].append(row)
                if not args.cached and j % 25 == 0:
                    print(model, suite, j + 1, "of", len(rows), flush=True)
        for subset in ds.values():
            keys = [r["sample_id"] for r in subset]
            yield group, metrics.evaluate(
                subset,
                *({k: table[k] for k in keys} for table in (base, probes, observations))
            )


def main(args):
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    files = [__file__, metrics.__file__, args.calibration / "scores.inputs.json"]
    inputs = {str(f): digest(f) for f in files}
    pinned = read(files[-1])
    results, diagnostics = [], []
    for model in args.models:
        for group, (scores, effects) in run_model(cfg, args, model, pinned, inputs):
            info = dict(group=group, model=model, device=args.device, limit=args.limit)
            results.extend(dict(**info, **r) for r in scores)
            diagnostics.extend(dict(**info, **r) for r in effects)
        gc.collect()
        if not args.cached and args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    prefix = "pilot" if args.limit else "scores"
    if not diagnostics:
        raise ValueError("No evaluated positions. Increase sample size.")
    for stem, rows in ((prefix, results), (prefix + "-slots", diagnostics)):
        dest = args.output / (stem + ".csv")
        print(stem, write_table(rows, dest), "rows")
        save(dest.with_suffix(".inputs.json"), dict(inputs=inputs, output_sha256=digest(dest)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument("--root", type=Path, default=Path("runs/evidence"))
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--font", type=Path, default=Path("/mnt/c/Windows/Fonts/simkai.ttf"))
    parser.add_argument("--groups", choices=calibration.SETS, nargs="+", required=True)
    parser.add_argument("--models", choices=MODELS, nargs="+", default=MODELS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--source-device", default="cuda:0")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--cached", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("A pilot needs at least one example")
    if any(len(items) != len(set(items)) for items in (args.models, args.groups)):
        parser.error("Repeated inputs")
    main(args)

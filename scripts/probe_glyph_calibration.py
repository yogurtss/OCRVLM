#!/usr/bin/env python3
"""Test a frozen model's second choice with same-size local glyph controls."""

from __future__ import annotations

import argparse
import csv
import gc
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageFont
import torch

from run_hncd_config import load_config
from score_evidence import DEFAULT_MODELS
from score_public_mini import paired
from ocr_mech.adapters import context_lines, context_paddle
from ocr_mech.config import digest, read, save
from ocr_mech.data import render
from ocr_mech.data.server import read_rows
from ocr_mech.data.single_reader import pixel_hash
from ocr_mech.interventions import glyph_calibration, word_check, word_views
from ocr_mech.metrics import glyph_calibration as metrics


SETS = {
    "lines_726": (
        "center",
        ("vis_check", "vis_probe", "vis_shift", "vis_sibling", "hwdb_check", "hwdb_repeat"),
    ),
    "recheck": ("recheck", ("vis_recheck", "hwdb_recheck")),
    "transfer": ("transfer", ("vis_transfer", "hwdb_test8")),
    "hwdb_passage": ("transfer", ("hwdb_passage",)),
    "grid_check": ("grid", ("vis_grid", "hwdb_grid")),
}


def original(cfg, folder, model, inputs):
    directory = folder / model
    manifest = folder / "manifest.jsonl"
    baseline = directory / "baseline.jsonl"
    run = read(directory / "run.json")
    for path in (manifest, baseline):
        inputs[str(path)] = digest(path)
    expected = dict(
        model=cfg["models"][model],
        runtime=cfg["runtime"],
        manifest_sha256=inputs[str(manifest)],
        seed=cfg["seed"],
    )
    if any(run[k] != v for k, v in expected.items()):
        raise ValueError(f"Different baseline configuration {folder}")
    local = {}
    for key in ("path", "adapter"):
        if key in run["model"]:
            for path in Path(run["model"][key]).glob("*.safetensors"):
                st = path.stat()
                local[str(path.resolve())] = [st.st_size, st.st_mtime_ns]
    if not local or run["local_weights"] != local:
        raise ValueError(f"Stale local weights for {model}")
    rows = read_rows(manifest)
    records = paired(baseline, rows)
    for r in rows:
        p = records[r["sample_id"]]
        if r["task"] != "text" or p["n_tokens"] != len(p["token_ids"]):
            raise ValueError(f"Missing original IDs for {r['sample_id']}")
    return rows, records, local


def run_model(cfg, args, model, inputs):
    code = [
        glyph_calibration,
        word_check,
        word_views,
        render,
        context_lines,
        context_paddle,
    ]
    info = dict(
        device=args.device,
        model=cfg["models"][model],
        runtime=cfg["runtime"],
        seed=cfg["seed"],
        font=digest(args.font),
        driver=digest(__file__),
        implementation=[digest(m.__file__) for m in code],
    )
    font = ImageFont.truetype(str(args.font), 80)
    ctx = None
    for group in args.groups:
        root, suites = SETS[group]
        buckets = defaultdict(list)
        observations = {}
        base = {}
        for suite in suites:
            rows, records, weights = original(cfg, args.root / root / suite, model, inputs)
            for i, r in enumerate(rows[: args.limit]):
                key = r["sample_id"]
                if key in base or Path(key).name != key:
                    raise ValueError(f"Repeated or invalid sample ID {key}")
                p = records[key]
                base[key] = p
                buckets[r["source"]].append(r)
                path = args.output / suite / model / (key + ".json")
                with Image.open(Path(cfg["bench_root"]) / r["image"]) as im:
                    image = im.convert("RGB")
                pixels = pixel_hash(image)
                if r.get("pixel_sha256") and pixels != r["pixel_sha256"]:
                    raise ValueError(f"Changed pixels {key}")
                raw = dict(text=p["pred"], ids=p["token_ids"], truncated=p["at_limit"])
                spec = dict(
                    info, weights=weights, id=key, pixels=pixels, size=list(image.size), **raw
                )
                if not args.cached and not path.exists():
                    if ctx is None:
                        ctx = context_lines.line_context(info["model"], cfg["runtime"], args.device)
                        if ctx.model.training or any(
                            p.requires_grad for p in ctx.model.parameters()
                        ):
                            raise ValueError("Frozen evaluation only")
                    item = glyph_calibration.observe(ctx, font, image, **raw)
                    save(path, dict(protocol=spec, item=item))
                data = read(path)
                if data["protocol"] != spec:
                    raise ValueError(f"Stale glyph observation {path}")
                inputs[str(path)] = digest(path)
                observations[key] = data["item"]
                if not args.cached and i % 25 == 0:
                    print(model, suite, i + 1, "of", len(rows), flush=True)
        for rows in buckets.values():
            keys = [r["sample_id"] for r in rows]
            scores = metrics.summarize(
                rows, {k: base[k] for k in keys}, {k: observations[k] for k in keys}
            )
            for score in scores:
                yield dict(
                    group=group,
                    model=model,
                    device=args.device,
                    pilot_limit=args.limit,
                    **score,
                )
    del ctx
    gc.collect()
    if args.device.startswith("cuda") and not args.cached:
        torch.cuda.empty_cache()


def main(args):
    if args.limit is not None and args.limit <= 0:
        raise ValueError("Need a positive pilot size")
    if len(set(args.groups)) != len(args.groups) or len(set(args.models)) != len(args.models):
        raise ValueError("Repeated group or model")
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    inputs = dict(driver=digest(__file__), metrics=digest(metrics.__file__))
    results = [r for m in args.models for r in run_model(cfg, args, m, inputs)]
    table = "pilot" if args.limit else "scores"
    with (args.output / (table + ".csv")).open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in results for k in r)))
        writer.writeheader()
        writer.writerows(results)
    save(args.output / (table + ".inputs.json"), inputs)
    print(len(results), "comparisons")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument("--font", type=Path, default=Path("/mnt/c/Windows/Fonts/simkai.ttf"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--groups", nargs="+", choices=SETS, required=True)
    parser.add_argument("--models", nargs="+", choices=DEFAULT_MODELS, default=DEFAULT_MODELS)
    parser.add_argument("--root", type=Path, default=Path("runs/evidence"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cached", action="store_true")
    parser.add_argument("--limit", type=int)
    main(parser.parse_args())

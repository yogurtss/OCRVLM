#!/usr/bin/env python3
"""Independently read the original and the grid-protected image with PP-OCRv6."""

from argparse import ArgumentParser
from pathlib import Path

from PIL import Image
import torch

from evidence_ctc import load_control
from run_hncd_config import load_config
from score_evidence import SETS
from ocr_mech.adapters import ctc
from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.data.single_reader import pixel_hash
from ocr_mech.interventions import (
    border_ink, cell_grid, center_strip, line_prefilter, line_scope, local_line, ruled_paper,
)


GROUPS = {
    "lines_726": ("history", SETS["lines_726"], 726),
    "lines_183": ("history", SETS["lines_183"], 183),
    "vis_cover": ("history", ["vis_cover"], 192),
    "vis_dev": ("history", ["vis_dev"], 90),
    "vis_reserve": ("history", ["vis_reserve"], 51),
    "followup": ("center", SETS["followup"], 736),
    "transfer": ("transfer", SETS["transfer"], 1112),
    "hwdb_passage": ("transfer", SETS["hwdb_passage"], 311),
    "recheck": ("recheck", SETS["recheck"], 588),
    "grid_check": ("grid", SETS["grid_check"], 441),
    "cells": ("cells", ["vis_cells", "hwdb_cells"], 508),
}


def protocol(args):
    deps = (ctc, border_ink, cell_grid, center_strip, line_prefilter,
            line_scope, local_line, ruled_paper)
    code = {Path(f).name: digest(f) for f in [__file__, *(m.__file__ for m in deps)]}
    return dict(device=args.device, version=str(torch.__version__), revision=ctc.REVISION,
                weights=ctc.FILES, config=digest(args.config), code=code)


def views(image):
    """The image selection has no access to the reader or either transcribed string."""
    changed, info = local_line.views(image)
    if image.size != changed.size or image.mode != "RGB" or changed.mode != "RGB":
        raise ValueError("Unexpected canvas change")
    pixels, result = pixel_hash(image), pixel_hash(changed)
    if not info["masked_input"] and pixels != result:
        raise ValueError("Changed pixels on a rejected mask")
    return changed, dict(pixels=pixels, result=result, masked=info["masked_input"])


def read_pair(reader, image, changed, masked):
    raw = reader.read(image)[0]
    chosen = reader.read(changed)[0] if masked else raw
    return dict(raw=raw, pred=chosen)


def check(entries, rows):
    by_id = {entry["sample_id"]: entry for entry in entries}
    if (not entries or len(by_id) != len(rows) or len(entries) != len(rows)
            or set(by_id) != {r["sample_id"] for r in rows}):
        raise ValueError("Expected one PP6 record per input")
    for r in rows:
        entry = by_id[r["sample_id"]]
        if r.get("pixel_sha256", entry["pixels"]) != entry["pixels"]:
            raise ValueError("Changed line pixels")
        if not isinstance(entry["raw"], str) or not isinstance(entry["pred"], str):
            raise ValueError("Missing independent reading")
        if not entry["masked"] and (
            entry["result"] != entry["pixels"] or entry["raw"] != entry["pred"]
        ):
            raise ValueError("Unmasked control changed")
    return by_id


def cached(file, settings, rows, inputs):
    entry = read(file)
    if entry["settings"] != settings:
        raise ValueError(f"PP6 run configuration changed at {file}")
    inputs[str(file)] = digest(file)
    return check(entry["items"], rows)


@torch.inference_mode()
def run(args, cfg):
    params = protocol(args)
    inputs, reader = {}, None
    for name, (folder, suites, expected) in GROUPS.items():
        total = 0
        for suite in suites:
            directory = args.root / folder / suite
            manifest = directory / "manifest.jsonl"
            rows = read_rows(manifest)
            inputs[str(manifest)] = digest(manifest)
            previously = load_control(directory, inputs)
            if not previously or set(previously) != {r["sample_id"] for r in rows}:
                raise ValueError("Missing original standalone PP6 control")
            path = args.output / (suite + ".json")
            settings = dict(params, suite=suite, manifest=inputs[str(manifest)])
            if not path.exists() and not args.cached:
                if reader is None:
                    reader = ctc.LineCTC(cfg["optional_methods"]["evidence_lines"]["root"], args.device)
                    if reader.model.training or any(p.requires_grad for p in reader.model.parameters()):
                        raise ValueError("Expected a frozen auxiliary reader")
                items = []
                for i, row in enumerate(rows, 1):
                    with Image.open(Path(cfg["bench_root"]) / row["image"]) as im:
                        image = im.convert("RGB")
                    chosen, meta = views(image)
                    pair = read_pair(reader, image, chosen, meta["masked"])
                    items.append(dict(sample_id=row["sample_id"], **meta, **pair))
                    if i % 100 == 0:
                        print(suite, i, "of", len(rows), flush=True)
                check(items, rows)
                save(path, dict(settings=settings, items=items))
            observations = cached(path, settings, rows, inputs)
            for row in rows:
                k = row["sample_id"]
                with Image.open(Path(cfg["bench_root"]) / row["image"]) as im:
                    _, meta = views(im.convert("RGB"))
                if any(observations[k][key] != value for key, value in meta.items()):
                    raise ValueError(f"Different physical input for {k}")
            total += len(rows)
            drift = sum(v["raw"] != previously[k]["pred"] for k, v in observations.items())
            print(suite, len(rows), sum(t["masked"] for t in observations.values()), "masks",
                  drift, "earlier original differences", flush=True)
        if total != expected:
            raise ValueError(f"Unexpected size of {name}")
    save(args.output / "inputs.json", dict(settings=params, inputs=inputs))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--root", type=Path, default=Path("runs/evidence"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda:0"])
    p.add_argument("--cached", action="store_true")
    args = p.parse_args()
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    run(args, cfg)

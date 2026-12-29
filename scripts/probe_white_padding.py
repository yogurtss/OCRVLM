#!/usr/bin/env python3
"""Separate the effects of an artificial white border on extent and transcription."""

from argparse import ArgumentParser
from collections import Counter
import gc
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch

import probe_cross_grid as cross
from benchmark_frozen_mini import fingerprint
from run_hncd_config import load_config
from score_public_mini import paired
from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.data.single_reader import pixel_hash
from ocr_mech.interventions.local_line import views
from ocr_mech.metrics import border_ink, reader_contrast
from ocr_mech.report.evidence_tables import MODELS, write_table


GROUPS = {"hwdb_cells": 460, "vis_cells": 48, "three_quarters": 32, "full": 32}
FRESH = ("padded_grid", "padded_raw", "same_canvas")


def trim(image):
    """Remove equal whole white scanlines without shifting the vertical center."""
    if image.mode != "RGB":
        raise ValueError("Convert input to RGB before checking for white padding")
    ink = np.flatnonzero(np.any(np.asarray(image) != 255, axis=(1, 2)))
    if not ink.size:
        return image, 0
    n = int(min(ink[0], image.height - ink[-1] - 1))
    return (image.crop((0, n, image.width, image.height - n)) if n else image), n


def expand(core, n):
    return ImageOps.expand(core, (0, n, 0, n), "white") if n else core


def corrected(image):
    core, n = trim(image)
    masked, info = views(core)
    return core, masked, n, info["masked_input"]


def selected(image, keep_canvas=False):
    """Standalone centered-line reader input, with no access to a manifest."""
    _, chosen, n, masked = corrected(image)
    return (expand(chosen, n) if keep_canvas else chosen), n, masked


def arms(padded):
    grid, info = views(padded)
    core, chosen, n, masked = corrected(padded)
    images = dict(padded_grid=grid, padded_raw=padded, same_canvas=expand(chosen, n),
                  trimmed_raw=core, trimmed_grid=chosen)
    geometry = dict(trim=n, mask=masked, padded_mask=info["masked_input"],
                    pixels={k: pixel_hash(im) for k, im in images.items()})
    return images, geometry


def load_rgb(path):
    with Image.open(path) as fp:
        return fp.convert("RGB")


def plan(args, cfg):
    source = args.root / "cross-grid/plan.json"
    previous = read(source)
    if previous["driver"] != digest(cross.__file__):
        raise ValueError("Expected the cross-grid input plan")
    bench = Path(cfg["bench_root"])
    cases, counts = [], {}
    keys = {(c["suite"], c["key"]): c for c in previous["cases"]}
    if len(keys) != len(previous["cases"]):
        raise ValueError("Repeated source")
    for (suite, key), c in keys.items():
        image = load_rgb(bench / c["path"])
        if pixel_hash(image) != c["pixels"]:
            raise ValueError("Input changed")
        _, n = trim(image)
        level = key.split("_", 2)[2] if suite == "double_synthetic" else suite
        item = counts.setdefault(level, dict(n=0, margins=0))
        item["n"] += 1
        item["margins"] += int(n > 0)
        if level not in GROUPS:
            continue
        pair = keys[suite, key + "_pad"] if suite == "double_synthetic" else None
        pad = 8 if pair else (image.height + 9) // 10
        padded = expand(image, pad)
        if pair and pixel_hash(padded) != pair["pixels"]:
            raise ValueError("Expected existing double-row control")
        _, meta = arms(padded)
        if (meta["trim"] != pad or meta["pixels"]["trimmed_raw"] != c["pixels"]
                or meta["mask"] != c["masks"]["grid"]
                or pair and meta["padded_mask"] != pair["masks"]["grid"]):
            raise ValueError("Input or grid decision was not restored exactly")
        cases.append(dict(suite=suite, group=level, key=key, row=c["index"], path=c["path"],
                          pair=pair["key"] if pair else None, **meta))
    if len(keys) != 5185 or Counter(c["group"] for c in cases) != GROUPS:
        raise ValueError("Incomplete image panel")
    data = dict(driver=digest(__file__), source=digest(source),
                manifests=previous["manifests"], census=counts, cases=cases)
    path = args.output / "plan.json"
    if not path.exists() and not args.cached:
        save(path, data)
    if read(path) != data:
        raise ValueError("Changed geometry plan")
    for group in GROUPS:
        chunk = [r for r in cases if r["group"] == group]
        print(group, len(chunk), "clean", sum(c["mask"] for c in chunk),
              "padded", sum(c["padded_mask"] for c in chunk))


def old(args, cfg, plan, model, inputs):
    manifest, table = {}, {}
    for suite in sorted({c["suite"] for c in plan["cases"]}):
        parent = args.root / ("double" if suite == "double_synthetic" else "cells") / suite
        path, run_file = parent / "manifest.jsonl", parent / model / "run.json"
        inputs[str(path)], inputs[str(run_file)] = digest(path), digest(run_file)
        run = read(run_file)
        if (inputs[str(path)] != plan["manifests"][suite]
                or inputs[str(path)] != run["manifest_sha256"]
                or (run["model"], run["runtime"], run["seed"]) !=
                (cfg["models"][model], cfg["runtime"], cfg["seed"])
                or run["methods"]["grid_line"] != cfg["optional_methods"]["grid_line"]):
            raise ValueError("Changed reference run")
        rows = read_rows(path)
        manifest[suite] = rows
        for name in ("baseline", "grid_line"):
            file = parent / model / (name + ".jsonl")
            inputs[str(file)] = digest(file)
            table[suite, name] = paired(file, rows)
    return manifest, table


def prior(table, case, key, method, mask):
    v = table[case["suite"], method][key]
    if method == "grid_line" and v["masked_input"] != mask:
        raise ValueError("Existing mask disagrees")
    return dict(pred=v["pred"], ids=v["token_ids"], at_limit=v["at_limit"])


def generate(reader, images):
    cache = {}
    results = {}
    for name in FRESH:
        image = images[name]
        key = pixel_hash(image)
        if key not in cache:
            cache[key] = cross.single(reader, None, image, {}, False, False)
        results[name] = cache[key]
    return results


def assess(group, model, rows, items, cases):
    keys = [r["sample_id"] for r in rows]
    if (len(keys) != GROUPS[group] or len(keys) != len(set(keys))
            or set(keys) != items.keys() or items.keys() != cases.keys()):
        raise ValueError("Missing or repeated example")
    base = dict(group=group, model=model, masks=sum(c["mask"] for c in cases.values()),
                padded_masks=sum(c["padded_mask"] for c in cases.values()))
    systems = {method: {k: items[k][method] for k in keys}
               for method in (*FRESH, "trimmed_raw", "trimmed_grid")}
    for name, system in systems.items():
        flags = dict(at_limit=sum(v["at_limit"] for v in system.values()))
        if group in ("full", "three_quarters"):
            if any(r["tier"] != group for r in rows):
                raise ValueError("Mixed double-row requests")
            compared = dict(baseline=systems["padded_grid"], target=system)
            _, v = border_ink.compare_lines(rows, compared)
            yield dict(**base, **flags, **dict(v, method=name), metric="content_cer",
                       score=v["edits"] / v["chars"])
        else:
            stats = reader_contrast.outcomes(rows, [
                {k: v["pred"] for k, v in systems["padded_grid"].items()},
                {k: v["pred"] for k, v in system.items()},
            ])
            yield dict(**base, **flags, method=name, metric=stats["metric"], n=stats["n"],
                       chars=stats["chars"], groups=stats["groups"], score=stats["after"],
                       edits=stats["count_after"], net_edits_saved=stats["saved"],
                       delta=-stats["gain"], ci_low=-stats["ci_high"], ci_high=-stats["ci_low"],
                       changed=stats["changed"], rescued=stats["rescued"], harmed=stats["harmed"],
                       saved_without_best=stats["saved_without_best"])


@torch.inference_mode()
def run(args, cfg):
    file = args.output / "plan.json"
    plan = read(file)
    source = args.root / "cross-grid/plan.json"
    inputs = {str(file): digest(file), str(source): digest(source)}
    if (plan["driver"] != digest(__file__) or plan["source"] != inputs[str(source)]
            or Counter(c["group"] for c in plan["cases"]) != GROUPS):
        raise ValueError("Expected exact inputs and driver from --plan")
    scores = []
    for model in MODELS:
        manifest, table = old(args, cfg, plan, model, inputs)
        spec = cross.signature(cfg, model, args.device, file)
        reader = None
        for group in GROUPS:
            rows, items, cases = [], {}, {}
            for c in plan["cases"]:
                if c["group"] != group:
                    continue
                k, suite = c["key"], c["suite"]
                row = manifest[suite][c["row"]]
                if k != row["sample_id"] or c["path"] != row["image"]:
                    raise ValueError("Mismatched row")
                clean = load_rgb(Path(cfg["bench_root"]) / c["path"])
                images, image_meta = arms(expand(clean, c["trim"]))
                if any(v != c[key] for key, v in image_meta.items()):
                    raise ValueError("Changed image or selection")
                output = args.output / suite / model / f"{c['row']:04d}.json"
                if not output.exists() and not args.cached:
                    if reader is None:
                        reader = cross.new_reader(cfg, model, args.device, joint=False)
                    fresh = generate(reader, images)
                    save(output, dict(setup=spec, input=c, result=fresh, checksum=fingerprint(fresh)))
                result = cross.recorded(output, c, spec)
                if result.keys() != set(FRESH):
                    raise ValueError("Incomplete controls")
                inputs[str(output)] = digest(output)
                for name, method in [("raw", "baseline"), ("grid", "grid_line")]:
                    result["trimmed_" + name] = prior(table, c, k, method, c["mask"])
                    if c["pair"]:
                        existing = prior(table, c, c["pair"], method, c["padded_mask"])
                        if result["padded_" + name] != existing:
                            raise ValueError("Existing padded result differs")
                if not c["mask"] and result["trimmed_grid"] != result["trimmed_raw"]:
                    raise ValueError("Unmasked clean references differ")
                items[k], cases[k] = result, c
                rows.append(row)
                if len(rows) % 50 == 0:
                    print(model, group, len(rows), "finished", flush=True)
            scores.extend(assess(group, model, rows, items, cases))
            print(model, group, len(items), "checked", flush=True)
        del reader
        gc.collect()
        if not args.cached and args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    write_table(scores, args.output / "scores.csv")
    write_table([dict(group=k, **v) for k, v in plan["census"].items()],
                args.output / "margins.csv")
    save(args.output / "inputs.json", dict(inputs=inputs, driver=digest(__file__),
                                          device=args.device))


@torch.inference_mode()
def transcribe(cfg, model, device, path, keep_canvas=False):
    pixels, margin, masked = selected(load_rgb(path), keep_canvas)
    reader = cross.new_reader(cfg, model, device, joint=False)
    result = cross.single(reader, None, pixels, {}, False, False)
    return dict(pred=result["pred"], at_limit=result["at_limit"], margin=margin, masked=masked)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--root", type=Path, default=Path("runs/evidence"))
    parser.add_argument("--output", type=Path, default=Path("runs/evidence/white-padding"))
    parser.add_argument("--cached", action="store_true")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--image", type=Path)
    parser.add_argument("--model", choices=MODELS, default="paddle18")
    parser.add_argument("--keep-canvas", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    if args.plan:
        plan(args, cfg)
    elif args.run:
        run(args, cfg)
    elif args.cached:
        parser.error("The image mode always runs inference")
    else:
        item = transcribe(cfg, args.model, args.device, args.image, args.keep_canvas)
        print(json.dumps(item, ensure_ascii=False))

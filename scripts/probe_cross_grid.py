#!/usr/bin/env python3
"""Compare spacing, horizontal support and visible height before a single line read."""

from argparse import ArgumentParser
from copy import deepcopy
import gc
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from benchmark_frozen_mini import fingerprint, protocol
from probe_grid_auxiliary import GROUPS
from run_hncd_config import load_config
from ocr_mech.adapters import ctc
from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.data.single_reader import pixel_hash
from ocr_mech.experiments.frozen_inference import FrozenReader
from ocr_mech.interventions import cell_grid, line_prefilter
from ocr_mech.interventions.line_scope import Band
from ocr_mech.report.evidence_tables import MODELS


PANELS = dict(GROUPS, double=("double", ["double_synthetic", "double_merged"], 247))
RULES = ("grid", "wide", "pattern", "cross", "relative")


def support_fraction(size, band):
    """Count the same pixel centers as Band.isolate, accounting for clipped slopes."""
    width, height = size
    offset = band.slope * ((np.arange(width) + 0.5) / width - 0.5)
    y = (np.arange(height)[:, None] + 0.5) / height - offset
    return float(((y >= band.top) & (y <= band.bottom)).mean())


def spaced(centers):
    selected = []
    for x in centers:
        if not selected or x - selected[-1] >= 0.35:
            selected.append(x)
    return len(selected) >= 4 and selected[-1] - selected[0] >= 1.5


def choices(full, wide, regular, both_edges, shorter):
    """True selects the masked image. Wider protection sets can only refuse a mask."""
    pattern = wide or regular
    cross = pattern or (both_edges and full)
    relative = cross or (both_edges and shorter)
    return dict(grid=not full, wide=not wide, pattern=not pattern,
                cross=not cross, relative=not relative)


def decision(image):
    _, info = line_prefilter.prepare_line(image)
    if not info["masked_input"]:
        return dict.fromkeys(RULES, False), info
    band = Band(**info["band"])
    fraction = support_fraction(image.size, band)
    if not 0 < fraction <= 1:
        raise ValueError("Empty retained line")
    positions = cell_grid.fences(image)
    full = spaced(positions)
    if full != cell_grid.detect(image):
        raise ValueError("Grid detection no longer matches the original")
    wide = cell_grid.detect(image, min_span=0.5)
    both = min(info["top_rule"], info["bottom_rule"]) >= 0.3
    shorter = both and spaced(cell_grid.fences(image, support=0.8 * fraction))
    flags = choices(full, wide, cell_grid.regular(positions), both, shorter)
    return flags, dict(info, fraction=fraction)


def single(reader, path, image, info, mask, joint):
    """Generate on exactly one of the two images, then use the same field policy."""
    if mask and not info["masked_input"]:
        raise ValueError("Mask requested without a valid band")
    pixels = Band(**info["band"]).isolate(image) if mask else image
    if isinstance(reader, ctc.LineCTC):
        return dict(pred=reader.read(pixels)[0])
    decoder = reader.decoder
    meta = dict(task="text", source="unknown", sample_id="crop", quadrant="unknown")
    limit = decoder.cfg["runtime"]["max_new_tokens"]["text"]
    batch = decoder.adapter.prepare(pixels, meta)
    text, n, trace = decoder.decode(batch, "text", limit, "baseline")
    first = dict(info, pred=text, n_tokens=n, at_limit=n >= limit, latency_s=0,
                 masked_input=mask, **trace)
    result = dict(pred=text, ids=first["token_ids"], at_limit=first["at_limit"])
    if joint:
        reviewed = decoder.predict(path, meta, "grid_fields", {"grid_line": first})
        if reviewed["masked_input"] != mask:
            raise ValueError("Review used different image")
        result.update(fields=reviewed["pred"], fields_at_limit=reviewed["at_limit"],
                      line_read=reviewed.get("line_read"))
    return result


def new_reader(cfg, model, device, joint=True):
    if model == "pp6":
        return ctc.LineCTC(cfg["optional_methods"]["evidence_lines"]["root"], device)
    return FrozenReader(deepcopy(cfg), model, "line", "grid_fields" if joint else "grid_line", device)


@torch.inference_mode()
def transcribe(cfg, model, device, path, rule="relative", joint=True):
    with Image.open(path) as f:
        im = f.convert("RGB")
    flags, info = decision(im)
    choice = flags[rule]
    reader = new_reader(cfg, model, device, joint)
    item = single(reader, path, im, info, choice, joint and model != "pp6")
    return dict(masked=choice, pred=item.get("fields", item["pred"]))


def plan(args, cfg):
    specs, rows = {}, []
    bench = Path(cfg["bench_root"])
    for cohort, (matrix, suites, n) in PANELS.items():
        count = 0
        for suite in suites:
            source = args.root / matrix / suite / "manifest.jsonl"
            specs[suite] = digest(source)
            items = read_rows(source)
            if len({r["sample_id"] for r in items}) != len(items):
                raise ValueError("Repeated input")
            for i, row in enumerate(items):
                with Image.open(bench / row["image"]) as f:
                    image = f.convert("RGB")
                pixels = pixel_hash(image)
                if row.get("pixel_sha256", pixels) != pixels:
                    raise ValueError("Changed input pixels")
                flags, info = decision(image)
                changes = len(set(flags.values())) > 1
                rows.append(dict(
                    cohort=cohort, suite=suite, index=i, key=row["sample_id"], pixels=pixels,
                    path=row["image"], masks=flags, different=changes, info=info if changes else {},
                ))
                count += 1
            print(suite, len(items), sum(r["different"] for r in rows if r["suite"] == suite),
                  "different decisions", flush=True)
        if n != count:
            raise ValueError(f"Incomplete {cohort}")
    record = dict(driver=digest(__file__), manifests=specs, cases=rows)
    path = args.output / "plan.json"
    if not path.exists() and not args.cached:
        save(path, record)
    if record != read(path):
        raise ValueError("Inputs or decisions changed")


def signature(cfg, model, device, plan_file):
    spec = protocol(cfg, model, device) if model != "pp6" else dict(
        revision=ctc.REVISION, weights=ctc.FILES, device=device, code=digest(ctc.__file__),
    )
    return dict(model=model, driver=digest(__file__), plan=digest(plan_file), reader=fingerprint(spec))


def recorded(path, item, spec):
    saved = read(path)
    if (saved["setup"] != spec or saved["input"] != item
            or fingerprint(saved["result"]) != saved["checksum"]):
        raise ValueError(f"Changed decision or transcription at {path}")
    return saved["result"]


@torch.inference_mode()
def observe(args, cfg):
    plan_file = args.output / "plan.json"
    spec = read(plan_file)
    if spec["driver"] != digest(__file__):
        raise ValueError("Expected matching decision plan")
    paths = {str(plan_file): digest(plan_file)}
    for model in ("pp6", *MODELS):
        reader, count = None, 0
        settings = signature(cfg, model, args.device, plan_file)
        for item in spec["cases"]:
            if not item["different"] or (item["cohort"] == "double" and model == "pp6"):
                continue
            path = Path(cfg["bench_root"]) / item["path"]
            out = args.output / item["suite"] / model / f"{item['index']:04d}.json"
            if not out.exists() and not args.cached:
                with Image.open(path) as f:
                    im = f.convert("RGB")
                if pixel_hash(im) != item["pixels"] or decision(im) != (item["masks"], item["info"]):
                    raise ValueError("Changed image or geometry")
                joint = model != "pp6" and item["cohort"] != "double"
                if reader is None:
                    reader = new_reader(cfg, model, args.device)
                result = {key: single(reader, path, im, item["info"], mask, joint)
                          for key, mask in (("original", False), ("masked", True))}
                save(out, dict(setup=settings, input=item, result=result, checksum=fingerprint(result)))
            recorded(out, item, settings)
            paths[str(out)] = digest(out)
            count += 1
            if count % 20 == 0:
                print(model, count, "paired decisions", flush=True)
        print(model, count, "complete", flush=True)
        del reader
        gc.collect()
        if not args.cached and args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    save(args.output / "inputs.json", dict(device=args.device, inputs=paths))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--root", type=Path, default=Path("runs/evidence"))
    parser.add_argument("--output", type=Path, default=Path("runs/evidence/cross-grid"))
    parser.add_argument("--cached", action="store_true")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--observe", action="store_true")
    mode.add_argument("--image", type=Path)
    parser.add_argument("--model", choices=("pp6", *MODELS), default="paddle18")
    parser.add_argument("--rule", choices=RULES, default="relative")
    parser.add_argument("--single", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    if args.plan:
        plan(args, cfg)
    elif args.observe:
        observe(args, cfg)
    elif args.cached:
        parser.error("The image mode always runs inference")
    else:
        reading = transcribe(cfg, args.model, args.device, args.image, args.rule, not args.single)
        print(json.dumps(reading, ensure_ascii=False))

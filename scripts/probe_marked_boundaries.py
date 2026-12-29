#!/usr/bin/env python3
"""Ask for only the text between two synthetic marks on real single-line inputs."""

from __future__ import annotations

import argparse
import csv
import gc
from pathlib import Path

from PIL import Image
import torch

from run_hncd_config import load_config
from score_dataset_metrics import matrix_data
from score_evidence import load_lines
from score_line_arbitration import SOURCES
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.data.single_reader import pixel_hash
from ocr_mech.interventions import (
    marked_boundaries as marks,
    tagged_lines,
    center_strip,
    border_ink,
    ruled_paper,
    line_prefilter,
)
from ocr_mech.metrics.dataset_scores import matrix_pair
from ocr_mech.metrics.evidence import measure
from ocr_mech.metrics.line_arbitration import arbitrate
from ocr_mech.tracing import free_routes, stop_routes


def image(bench, row):
    with Image.open(bench / row["image"]) as source:
        rgb = source.convert("RGB")
    if pixel_hash(rgb) != row["pixel_sha256"]:
        raise ValueError("Image hash changed")
    return rgb


def design(args, config):
    lock, suites = SOURCES[args.batch]
    root = Path(config["bench_root"])
    roster = read(Path("configs/datasets") / (lock + ".lock.json"))["manifests"]
    for name in suites:
        manifest = args.matrix / name / "manifest.jsonl"
        if digest(manifest) != roster[name]:
            raise ValueError(f"Changed manifest {name}")
        rows = read_rows(manifest)
        specs = {}
        for r in rows:
            spec = marks.geometry(image(root, r))
            if spec:
                specs[r["sample_id"]] = spec
        yield name, rows, specs


def collect(args, config, model, identity, tests, inputs):
    ctx = None
    for suite, rows, specs in tests:
        results = {}
        for row in rows:
            k = row["sample_id"]
            if k not in specs:
                continue
            info = dict(
                identity,
                geometry=specs[k],
                pixels=row["pixel_sha256"],
                model=config["models"][model],
            )
            path = args.output / suite / model / (k + ".json")
            if not path.exists() and not args.cached:
                if ctx is None:
                    ctx = line_context(config["models"][model], config["runtime"], args.device)
                canvas = image(Path(config["bench_root"]), row)
                readings = marks.observe(ctx, canvas, info["labels"], args.font, specs[k])
                save(path, dict(protocol=info, readings=readings))
            data = read(path)
            if info != data["protocol"]:
                raise ValueError(f"Mismatched input {path}")
            results[k] = data["readings"]
            inputs[str(path)] = digest(path)
            if not args.cached and (len(results) % 20 == 1 or len(results) == len(specs)):
                print(suite, model, len(results), "of", len(specs), flush=True)
        yield suite, results
    del ctx


def score(args, config, model, suite, readings, labels, inputs):
    bench = Path(config["bench_root"])
    rows, methods = matrix_data(args.matrix, model, [suite], bench, inputs)
    systems = load_lines(args.matrix, [suite], model, methods, inputs)
    extra = arbitrate(bench, rows, systems, methods)
    observed = {
        "baseline": systems["baseline"],
        "center_read": systems["center_read"],
        "ruled_line": extra["ruled_line"],
        "clipped_line": extra["clipped_line"],
    }
    for k, base in systems["baseline"].items():
        for name, text in marks.controls(base, readings.get(k, {}), labels).items():
            observed.setdefault(name, {})[k] = dict(pred=text)
    meta = dict(
        suite=suite,
        model=model,
        eligible=len(readings),
        duplicates=sum(not r["duplicate"] for r in readings.values()),
        drift=max((r["drift"] for r in readings.values()), default=0),
        marker_closed=sum(
            marks.extract(r["forced"]["both"]["pred"], labels) is not None
            for r in readings.values()
        ),
        marker_caps=sum(r["forced"]["both"]["truncated"] for r in readings.values()),
    )
    comparisons = [("baseline", k, True) for k in observed]
    for name in ("forced_both", "forced_checked"):
        comparisons.extend((k, name, True) for k in observed if k not in (name, "baseline"))
    for result in measure(rows, observed, matrix_pair, comparisons):
        yield dict(**meta, **result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--batch", required=True, choices=SOURCES)
    p.add_argument("--matrix", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--models", nargs="+", default=["paddle18", "paddle16", "ovis"])
    p.add_argument("--cached", action="store_true")
    p.add_argument(
        "--font",
        type=Path,
        default=Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"),
    )
    args = p.parse_args()
    config = load_config(args.config)
    tests = list(design(args, config))
    labels = list(tagged_lines.tags("47" if args.batch == "center" else "38"))
    identity = dict(
        seed=config["seed"],
        runtime=config["runtime"],
        device=args.device,
        labels=labels,
        font=digest(args.font),
        driver=digest(__file__),
        modules={
            m.__name__: digest(m.__file__)
            for m in (
                tagged_lines,
                marks,
                line_prefilter,
                center_strip,
                border_ink,
                ruled_paper,
                free_routes,
                stop_routes,
            )
        },
    )
    torch.manual_seed(config["seed"])
    inputs = {}
    metrics = []
    for model in args.models:
        data = dict(collect(args, config, model, identity, tests, inputs))
        gc.collect()
        if args.device.startswith("cuda") and not args.cached:
            torch.cuda.empty_cache()
        for suite, outputs in data.items():
            metrics.extend(score(args, config, model, suite, outputs, labels, inputs))
    args.output.mkdir(exist_ok=True, parents=True)
    with (args.output / "effects.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in metrics for k in r)))
        writer.writeheader()
        writer.writerows(metrics)
    save(args.output / "inputs.json", inputs)
    print(len(metrics), "scores")


if __name__ == "__main__":
    main()

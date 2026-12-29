#!/usr/bin/env python3
"""Transfer FUNSD's fixed strip unchanged to three existing Chinese line panels."""

from argparse import ArgumentParser
from collections import Counter
import gc
from pathlib import Path

import torch

import probe_cross_grid as cross
from benchmark_frozen_mini import fingerprint, roster
from probe_white_padding import load_rgb
from run_hncd_config import load_config
from score_public_mini import paired
from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.data.single_reader import pixel_hash
from ocr_mech.interventions.line_scope import Band
from ocr_mech.metrics import paired_blocks
from ocr_mech.metrics.dataset_scores import matrix_pair
from ocr_mech.metrics.evidence import measure
from ocr_mech.report.evidence_tables import MODELS, write_table


PANELS = dict(vis_check=("history", 90), vis_cells=("cells", 48), hwdb_cells=("cells", 460))
METHODS = ("baseline", "fixed", "gated_fixed", "grid_line")
CONTRASTS = (("fixed", "grid_line"), ("fixed", "gated_fixed"), ("gated_fixed", "grid_line"))


def fixed(image):
    """Match data.form_margins including treatment of pixels exactly on a boundary."""
    return Band(0, 0.2, 0.8, 0, 0.6).isolate(image)


def select(rows, mini, n):
    """Join to the locked mini without assuming any order or using a different 90-row set."""
    by_id = {r["sample_id"]: r for r in rows}
    keys = [r["sample_id"] for r in mini]
    if (len(rows) != len(by_id) or len(keys) != len(set(keys))
            or len(keys) != n or not set(keys) <= by_id.keys()):
        raise ValueError("Incomplete or repeated panel")
    for k, r in zip(keys, mini, strict=True):
        if any(r[f] != by_id[k][f] for f in ("image", "group_id", "task", "gt")):
            raise ValueError("Mini line identity mismatch")
    return set(keys)


def plan(args, cfg):
    bench = Path(cfg["bench_root"])
    sources = {}
    lines, _ = roster(bench, sources)
    mini = [r for r in lines if r["granularity"] == "line"]
    lock = Path("configs/datasets/cell_retest.lock.json")
    original = args.root / "cross-grid/plan.json"
    sources.update({str(f): digest(f) for f in (lock, original)})
    previous = read(original)
    cases = []
    for suite, (matrix, n) in PANELS.items():
        file = args.root / matrix / suite / "manifest.jsonl"
        sources[str(file)] = digest(file)
        if (sources[str(file)] != previous["manifests"][suite]
                or matrix == "cells" and sources[str(file)] != read(lock)["manifests"][suite]):
            raise ValueError("Different historical or cell panel")
        rows = read_rows(file)
        keys = select(rows, mini if suite == "vis_check" else rows, n)
        indices = {c["key"]: c for c in previous["cases"] if c["suite"] == suite}
        for i, row in enumerate(rows):
            key = row["sample_id"]
            if key not in keys:
                continue
            image = load_rgb(bench / row["image"])
            old = indices[key]
            if (old["index"], old["path"], old["pixels"]) != (i, row["image"], pixel_hash(image)):
                raise ValueError("Changed original line image")
            active = cross.decision(image)[0]["grid"]
            if active != old["masks"]["grid"]:
                raise ValueError("Mask changed")
            cases.append(dict(suite=suite, key=key, path=row["image"], row=i,
                              active=active, source=old["pixels"], fixed=pixel_hash(fixed(image))))
        print(suite, n, "active", sum(c["active"] for c in cases if c["suite"] == suite))
    data = dict(driver=digest(__file__), sources=sources, cases=cases)
    target = args.output / "plan.json"
    if not target.exists() and not args.cached:
        save(target, data)
    if read(target) != data:
        raise ValueError("Plan changed")


def references(args, cfg, suite, model, inputs):
    folder = args.root / PANELS[suite][0] / suite
    path = folder / "manifest.jsonl"
    rows = read_rows(path)
    run_file = folder / model / "run.json"
    run = read(run_file)
    if (run["manifest_sha256"] != inputs[str(path)]
            or (run["model"], run["runtime"], run["seed"]) !=
            (cfg["models"][model], cfg["runtime"], cfg["seed"])
            or run["methods"]["grid_line"] != cfg["optional_methods"]["grid_line"]):
        raise ValueError("Changed reference settings")
    inputs[str(run_file)] = digest(run_file)
    systems = {}
    for name in ("baseline", "grid_line"):
        file = folder / model / (name + ".jsonl")
        inputs[str(file)] = digest(file)
        systems[name] = paired(file, rows)
    return rows, systems


def decisions(active, raw, grid, strip):
    if grid["masked_input"] != active:
        raise ValueError("Changed grid decision")
    if not active and any(raw[f] != grid[f] for f in ("pred", "at_limit", "token_ids")):
        raise ValueError("Inactive grid altered transcription")
    return dict(baseline=raw, fixed=strip, gated_fixed=strip if active else raw, grid_line=grid)


def scores(suite, model, rows, systems, active):
    pairs = [("baseline", m, True) for m in METHODS] + [(a, b, True) for a, b in CONTRASTS]
    masks = dict(baseline=0, fixed=len(rows), gated_fixed=active, grid_line=active)
    for v in measure(rows, systems, matrix_pair, pairs):
        a, b = v["reference"], v["method"]
        if (a, b) in CONTRASTS:
            test = paired_blocks.block_gain(rows, systems[a], systems[b])
            v.update(paired=test["probability"], saved_without_best=test["saved_without_best"])
        yield dict(cohort="mini" if suite == "vis_check" else suite, model=model,
                   masked=masks[b], at_limit=sum(r["at_limit"] for r in systems[b].values()), **v)


@torch.inference_mode()
def run(args, cfg):
    file = args.output / "plan.json"
    dataset = read(file)
    inputs = {str(file): digest(file), **dataset["sources"]}
    if (dataset["driver"] != digest(__file__) or any(digest(k) != v for k, v in inputs.items())
            or Counter(c["suite"] for c in dataset["cases"]) !=
            {k: v[1] for k, v in PANELS.items()}):
        raise ValueError("Changed panels, scripts or sources")
    output = []
    for model in MODELS:
        spec = cross.signature(cfg, model, args.device, file)
        reader = None
        for suite in PANELS:
            full, reference = references(args, cfg, suite, model, inputs)
            records, systems = [], {m: {} for m in METHODS}
            active = 0
            for c in dataset["cases"]:
                if c["suite"] != suite:
                    continue
                k = c["key"]
                row = full[c["row"]]
                image = load_rgb(Path(cfg["bench_root"]) / c["path"])
                pixels = fixed(image)
                if ((row["sample_id"], row["image"]) != (k, c["path"])
                        or pixel_hash(image) != c["source"] or pixel_hash(pixels) != c["fixed"]
                        or k in systems["fixed"]):
                    raise ValueError("Repeated or mismatched example")
                path = args.output / suite / model / f"{c['row']:04d}.json"
                if not path.exists() and not args.cached:
                    if reader is None:
                        reader = cross.new_reader(cfg, model, args.device, joint=False)
                    result = cross.single(reader, None, pixels, {}, False, False)
                    save(path, dict(setup=spec, input=c, result=result, checksum=fingerprint(result)))
                item = cross.recorded(path, c, spec)
                inputs[str(path)] = digest(path)
                values = decisions(c["active"], reference["baseline"][k],
                                   reference["grid_line"][k], item)
                for m, result in values.items():
                    systems[m][k] = result
                records.append(row)
                active += c["active"]
                if len(records) % 50 == 0:
                    print(model, suite, len(records), "finished", flush=True)
            output.extend(scores(suite, model, records, systems, active))
            print(model, suite, len(records), "checked", flush=True)
        del reader
        gc.collect()
        if not args.cached and args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    tests = [r for r in output if "paired" in r]
    if len(tests) != len(MODELS) * len(PANELS) * len(CONTRASTS):
        raise ValueError("Missing comparisons")
    corrected = paired_blocks.holm([r["paired"] for r in tests])
    for r, p in zip(tests, corrected, strict=True):
        r.update(p=float(r.pop("paired")), p_holm=float(p))
    write_table(output, args.output / "scores.csv")
    save(args.output / "inputs.json", dict(inputs=inputs, driver=digest(__file__),
                                          device=args.device))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument("--root", type=Path, default=Path("runs/evidence"))
    parser.add_argument("--output", type=Path, default=Path("runs/evidence/fixed-band"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cached", action="store_true")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    if args.plan:
        plan(args, cfg)
    else:
        run(args, cfg)

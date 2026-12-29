#!/usr/bin/env python3
"""Standalone five-view word repair with independent CTC and previous-batch controls."""

from __future__ import annotations

import argparse
import csv
import gc
from pathlib import Path

import torch

from build_word_controls import LOCK
from probe_word_regions import LOCK as PREVIOUS
from probe_word_regions import compare, load_image, load_samples, protocol, reference, signature
from run_hncd_config import load_config
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.adapters.ctc import LineCTC, REVISION
from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.interventions import word_repair, word_views, word_vote
from ocr_mech.metrics import word_repair as metrics

SUITES = ("siblings", "controls", "repeat", "ordinary")


def manifest(bench, suite):
    lock = read(LOCK)
    if digest(PREVIOUS) != lock["parent"]:
        raise ValueError("Changed reference sample selection")
    if suite not in lock["sets"]:
        return load_samples(bench, suite)
    path = bench / "word_regions" / (suite + ".jsonl")
    rows = read_rows(path)
    entry = lock["sets"][suite]
    if digest(path) != entry["digest"] or len(rows) != entry["n"]:
        raise ValueError(f"Unexpected controls {suite}")
    return rows


def evaluate(cfg, args):
    bench = Path(cfg["bench_root"])
    ids = {s: manifest(bench, s) for s in args.suites}
    basic = dict(
        seed=cfg["seed"],
        device=args.device,
        driver=digest(__file__),
        code=[digest(m.__file__) for m in (word_repair, word_views, word_vote)],
        runtime=cfg["runtime"],
        roster=digest(LOCK),
    )
    inputs = {"metrics": digest(metrics.__file__)}
    pp6, scores = {}, []
    for model in ["pp6", *args.models]:
        ctx = None
        for suite, rows in ids.items():
            past, observations = [], []
            spec = cfg["models"][model] if model != "pp6" else REVISION
            compare_batches = suite in {"repeat", "ordinary"} and model != "pp6"
            if compare_batches:
                old_sig = signature(cfg, model, "read", args.device)
            for i, row in enumerate(rows):
                key = row["sample_id"]
                path = args.output / suite / model / (key + ".json")
                sig = dict(basic, id=key, model=spec, pixel=row["pixel_sha256"])
                if not args.cached and not path.is_file():
                    image = load_image(bench, row)
                    if ctx is None:
                        if model == "pp6":
                            ctx = LineCTC(
                                cfg["optional_methods"]["evidence_lines"]["root"], args.device
                            )
                        else:
                            ctx = line_context(spec, cfg["runtime"], args.device)
                        if any(p.requires_grad for p in ctx.model.parameters()):
                            raise ValueError("Need frozen inference")
                    if model == "pp6":
                        item = word_views.compact(ctx.read(image)[0])
                    else:
                        item = word_repair.observe(ctx, image)
                    save(path, dict(protocol=sig, item=item))
                    if i % 40 == 0 or i == len(rows) - 1:
                        print(suite, model, i + 1, "of", len(rows), flush=True)
                value = compare(path, sig)
                inputs[str(path)] = digest(path)
                observations.append(value)
                if compare_batches:
                    parent = args.previous / suite
                    source = reference(parent, row, model, "read")
                    expected = protocol(parent, row, model, "read", old_sig)
                    cached = compare(source, expected)
                    inputs[str(source)] = digest(source)
                    past.append(word_repair.choices(cached["readings"]))
            if model == "pp6":
                pp6[suite] = observations
                continue
            for result in metrics.assess(rows, observations, past or None, pp6[suite]):
                scores.append(dict(model=model, suite=suite, **result))
        del ctx
        gc.collect()
        if not args.cached and args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    with (args.output / "effects.csv").open("w", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(scores[0]))
        writer.writeheader()
        writer.writerows(scores)
    save(args.output / "inputs.json", inputs)
    print(len(scores), "contrasts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--models", nargs="+", default=["paddle18", "paddle16", "ovis"])
    parser.add_argument("--suites", choices=SUITES, nargs="+", default=SUITES)
    parser.add_argument("--previous", type=Path, default=Path("runs/evidence/words"))
    parser.add_argument("--cached", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    evaluate(cfg, args)

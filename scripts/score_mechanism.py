#!/usr/bin/env python3
"""Separate synthetic mechanisms from real gains and test selector identifiability."""

import argparse
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PIL import Image
from score_public_mini import paired

from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.interventions.factorial import FactorialConfig, select_edit
from ocr_mech.interventions.rulings import grid_read
from ocr_mech.metrics.context import event
from ocr_mech.metrics.public_mini import measures, paired_interval


def score(folder, methods, root):
    source = folder.parent / "manifest.jsonl"
    params = read(folder / "run.json")
    if digest(source) != params["manifest_sha256"]:
        raise ValueError("Manifest changed")
    rows = read_rows(source)
    methods = ["baseline"] + methods
    outputs = {m: paired(folder / f"{m}.jsonl", rows) for m in methods}
    report = {
        "manifest": digest(source),
        "predictions": {m: digest(folder / f"{m}.jsonl") for m in methods},
        "results": {},
    }
    slices = defaultdict(list)
    for r in rows:
        if r["source"].startswith("cf_"):
            slices["counterfactual"].append(r)
        elif r.get("kind") in ("rowspan", "nested"):
            slices[r["kind"]].append(r)
        else:
            raise ValueError(
                "This script is only for the counterfactual table and context transfer suites"
            )
    for label, items in slices.items():
        values = defaultdict(list)
        for r in items:

            def utility(pred, label=label, r=r):
                if label == "counterfactual":
                    return measures("table", r["gt"], pred)["TEDS-S"]
                return float(event(r, pred) == r["x"])

            k = r["sample_id"]
            initial = outputs["baseline"][k]["pred"]
            if r["task"] == "table":
                with Image.open(root / r["image"]) as img:
                    candidate, _ = grid_read(img, initial)
                values["grid"].append(utility(candidate))
            for name, output in outputs.items():
                record = output[k]
                values[name].append(utility(record["pred"]))
                cfg = params["methods"][name].copy()
                if cfg.pop("engine", None) != "factorial":
                    continue
                options = FactorialConfig(**cfg)
                edits = record["edits"]
                for mode in (
                    "likelihood",
                    "history",
                    "visual",
                    "additive",
                    "interaction",
                    "conditional",
                    "anchored",
                ):
                    pick = select_edit(edits, options, mode)
                    pred = pick["pred"] if pick else initial
                    if mode == options.selector:
                        if pred != record["pred"]:
                            raise ValueError(f"Stored selector mismatch for {k}")
                        continue
                    values[name + "_" + mode].append(utility(pred))
                values[name + "_oracle"].append(
                    max([utility(initial)] + [utility(e["pred"]) for e in edits])
                )
            if "guarded" in outputs and r["task"] == "formula":
                values["render_only"].append(
                    utility(outputs["guarded"][k].get("image_choice", initial))
                )
        group_ids = [r["group_id"] for r in items]
        results = report["results"][label] = {}
        if label == "nested":
            # An intervention can leave the selected relation correct while damaging other terms.
            for name, output in outputs.items():
                values[name + "_full_exact"] = [
                    measures("formula", r["gt"], output[r["sample_id"]]["pred"])["exact"]
                    for r in items
                ]
        for name, values_j in values.items():
            reference = "baseline_full_exact" if name.endswith("_full_exact") else "baseline"
            diffs = [y - x for x, y in zip(values[reference], values_j, strict=True)]
            result = dict(
                n=len(diffs),
                groups=len(set(group_ids)),
                mean=sum(values_j) / len(diffs),
                correct=sum(y == 1 for y in values_j),
                delta=sum(diffs) / len(diffs),
                ci95=paired_interval(diffs, group_ids),
                wins=sum(d > 1e-9 for d in diffs),
                losses=sum(d < -1e-9 for d in diffs),
            )
            results[name] = result
            print(
                label,
                name,
                result["n"],
                round(result["mean"], 5),
                result["correct"],
                result["wins"],
                result["losses"],
            )
    save(folder / "mechanism_report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--methods", nargs="+", default=["factorial", "anchored", "guarded"])
    parser.add_argument(
        "--bench-root", type=Path, default=os.getenv("OCR_BENCH_ROOT", "data/benchmarks")
    )
    args = parser.parse_args()
    for folder in args.folders:
        score(folder, args.methods, args.bench_root)

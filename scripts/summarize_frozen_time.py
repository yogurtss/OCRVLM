#!/usr/bin/env python3
"""Verify timed output hashes against the same 32 requests in each complete line matrix."""

from __future__ import annotations

import argparse
from pathlib import Path

from profile_frozen import sample
from run_hncd_config import load_config
from score_dataset_metrics import matrix_data
from score_evidence import load_lines
from ocr_mech.config import digest, read, save
from ocr_mech.experiments.matrix import plan
from ocr_mech.metrics import frozen_time, grid_lines
from ocr_mech.metrics.line_arbitration import arbitrate
from ocr_mech.report.evidence_tables import MODELS, write_table

SUITES = ("hwdb_followup", "vis_followup")


def evaluate(args, cfg, inputs):
    bench = Path(cfg["bench_root"])
    device = None
    choices = frozen_time.GRID_METHODS if args.grid else frozen_time.METHODS
    prefix = "latency-grid" if args.grid else "latency"
    for model in MODELS:
        names = plan(cfg, [model], list(choices))[model]
        for suite in SUITES:
            source = args.root / f"{prefix}-{suite}-{model}.json"
            inputs[str(source)] = digest(source)
            data = read(source)
            expected = dict(
                source_sha256=digest(args.matrix / suite / "manifest.jsonl"),
                seed=cfg["seed"],
                model=cfg["models"][model],
                runtime=cfg["runtime"],
                methods={k: cfg["methods"][k] for k in names},
                repeats=2,
                per_task=32,
            )
            if any(data[k] != value for k, value in expected.items()):
                raise ValueError(f"Timing configuration mismatch for {source}")
            session = data["device"], data["pytorch"]
            device = device or session
            if session != device:
                raise ValueError("Different devices or inference builds")
            run = read(args.matrix / suite / model / "run.json")
            if any(run[k] != expected[k] for k in ("seed", "model", "runtime")):
                raise ValueError("Inconsistent original model")
            rows, raw = matrix_data(args.matrix, model, [suite], bench, inputs)
            selected = sample(rows, 32, cfg["seed"])
            methods = load_lines(args.matrix, [suite], model, raw, inputs)
            methods.update(arbitrate(bench, rows, methods, raw))
            methods.update({n: raw[n] for n in ("line_prefilter", "filtered_fields")})
            methods.update(grid_lines.replay(bench, selected, methods)[0])
            for scores in frozen_time.summarize(data, selected, methods, grid=args.grid):
                yield dict(model=model, suite=suite, device=device[0], pytorch=device[1], **scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/evidence"))
    parser.add_argument("--matrix", type=Path, default=Path("runs/evidence/center"))
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--grid", action="store_true", help="Use the separate grid revision runs")
    args = parser.parse_args()
    inputs = dict(driver=digest(__file__), summaries=digest(frozen_time.__file__))
    results = list(evaluate(args, load_config(args.config), inputs))
    print(write_table(results, args.output), "cost summaries")
    save(args.output.with_suffix(".inputs.json"), dict(inputs=inputs, output=digest(args.output)))

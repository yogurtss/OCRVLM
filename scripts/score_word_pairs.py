#!/usr/bin/env python3
"""Count pairs transcribed exactly on both images, using only the free recognition stage."""

import argparse
import csv
from pathlib import Path

from run_hncd_config import load_config
from score_word_regions import load_samples, read_stage
from ocr_mech.config import save
from ocr_mech.metrics.word_pairs import pair_table


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--suites", nargs="+", choices=["matched_development", "matched_repeat"], required=True
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--models", nargs="+", default=["pp6", "paddle18", "paddle16", "ovis"])
    args = p.parse_args()
    cfg = load_config(args.config)
    inputs, results = {}, []
    for suite in args.suites:
        rows = load_samples(Path(cfg["bench_root"]), suite)
        for model in args.models:
            items = read_stage(cfg, args, suite, model, rows, "read", inputs)
            for r in pair_table(rows, items, ctc=model == "pp6"):
                results.append(dict(suite=suite, model=model, **r))
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "paired.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    save(args.output / "paired.inputs.json", inputs)
    print(len(results), "methods and suites")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Apply the frozen vote to cached unlabelled transcriptions, including the CTC control."""

import argparse
import csv
from pathlib import Path

from run_hncd_config import load_config
from score_word_regions import load_samples, read_stage
from ocr_mech.config import digest, save
from ocr_mech.interventions import word_vote
from ocr_mech.metrics.word_vote import summarize


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--models", nargs="+", default=["pp6", "paddle18", "paddle16", "ovis"])
    p.add_argument("--suites", nargs="+", required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    cfg = load_config(args.config)
    inputs, results = {"policy": digest(word_vote.__file__)}, []
    for s in args.suites:
        rows = load_samples(Path(cfg["bench_root"]), s)
        for m in args.models:
            items = read_stage(cfg, args, s, m, rows, "read", inputs)
            systems = [v if m == "pp6" else v["readings"] for v in items]
            results.extend(dict(model=m, suite=s, **r) for r in summarize(rows, systems))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    save(args.output.with_suffix(".inputs.json"), inputs)
    print(len(results), "word comparisons")


if __name__ == "__main__":
    main()

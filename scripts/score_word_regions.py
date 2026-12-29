#!/usr/bin/env python3
"""Report complete word accuracy and diagnostic label-pair scores in separate tables."""

import argparse
import csv
from pathlib import Path

from probe_word_regions import compare, load_samples, protocol, reference, signature
from run_hncd_config import load_config
from ocr_mech.config import digest, save
from ocr_mech.metrics.word_regions import explain, rates


def read_stage(cfg, args, suite, model, rows, stage, inputs):
    root = args.root / suite
    base = signature(cfg, model, stage, args.device)
    results = []
    for r in rows:
        path = reference(root, r, model, stage)
        spec = protocol(root, r, model, stage, base)
        results.append(compare(path, spec))
        inputs[str(path)] = digest(path)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--suites", nargs="+", required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--models", nargs="+", default=["pp6", "paddle18", "paddle16", "ovis"])
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--recognition-only", action="store_true")
    args = p.parse_args()
    cfg = load_config(args.config)
    records, probes, inputs = [], [], {}
    for suite in args.suites:
        rows = load_samples(Path(cfg["bench_root"]), suite)
        for m in args.models:
            entries = read_stage(cfg, args, suite, m, rows, "read", inputs)
            for kind in ("all", *sorted({r["kind"] for r in rows})):
                indices = [i for i, r in enumerate(rows) if kind in {"all", r["kind"]}]
                if kind != "all" and len(indices) == len(rows):
                    continue
                batch = [rows[i] for i in indices]
                scores = rates(batch, [entries[i] for i in indices], ctc=m == "pp6")
                records.extend(dict(suite=suite, model=m, kind=kind, **r) for r in scores)
            if m != "pp6" and suite != "ordinary" and not args.recognition_only:
                contrasts = read_stage(cfg, args, suite, m, rows, "explain", inputs)
                probes.extend(dict(suite=suite, model=m, **r) for r in explain(rows, contrasts))
    args.output.mkdir(parents=True, exist_ok=True)
    for name, values in (("recognition", records), ("explanation", probes)):
        if values:
            out = args.output / (name + ".csv")
            with out.open("w", encoding="utf8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(values[0]))
                writer.writeheader()
                writer.writerows(values)
            print(name, len(values))
    save(args.output / "inputs.json", inputs)


if __name__ == "__main__":
    main()

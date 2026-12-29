#!/usr/bin/env python3
"""Measure the cost of the equal-length filter on the same five-view readings."""

import argparse
import csv
from pathlib import Path

from probe_word_controls import SUITES, manifest
from run_hncd_config import load_config
from ocr_mech.config import digest, read, save
from ocr_mech.interventions import word_length, word_repair
from ocr_mech.metrics.word_repair import differences


def load_outputs(root, suite, model, cfg, rows, inputs):
    pinned = read(root / "inputs.json")
    data = []
    for row in rows:
        key = row["sample_id"]
        path = root / suite / model / (key + ".json")
        value = read(path)
        sig = value["protocol"]
        inputs[str(path)] = digest(path)
        if (
            inputs[str(path)] != pinned[str(path)] or sig["id"] != key
            or sig["model"] != cfg["models"][model] or sig["runtime"] != cfg["runtime"]
            or sig["pixel"] != row["pixel_sha256"] or sig["code"][0] != digest(word_repair.__file__)
        ):
            raise ValueError(f"Different reading {key}")
        data.append(word_length.choices(value["item"]))
    return data


def assess(rows, data):
    kinds = sorted({r["kind"] for r in rows})
    for kind in ["all", *kinds] if len(kinds) > 1 else ["all"]:
        idx = [i for i, r in enumerate(rows) if kind == "all" or r["kind"] == kind]
        part = [rows[i] for i in idx]
        pred = [data[i] for i in idx]
        for method in ("confirmed_insert", "confirmed_edit"):
            for ref in ("raw", "confirmed", "separated"):
                yield dict(kind=kind, **differences(part, pred, ref, method))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--models", nargs="+", default=["paddle18", "paddle16", "ovis"])
    p.add_argument("--suites", nargs="+", choices=SUITES, default=SUITES)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    cfg = load_config(args.config)
    result = []
    inputs = {"driver": digest(__file__), "policy": digest(word_length.__file__)}
    for suite in args.suites:
        rows = manifest(Path(cfg["bench_root"]), suite)
        for model in args.models:
            outputs = load_outputs(args.root, suite, model, cfg, rows, inputs)
            result.extend(dict(model=model, suite=suite, **r) for r in assess(rows, outputs))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf8") as f:
        table = csv.DictWriter(f, fieldnames=list(result[0]))
        table.writeheader()
        table.writerows(result)
    save(args.output.with_suffix(".inputs.json"), inputs)
    print(len(result), "comparisons")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Batch frozen OCR experiments. All paths are relative to the repository root."""

import argparse
from collections import Counter
import csv
from functools import lru_cache
import json
import multiprocessing
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import eval_mini_suite as scoring
from run_hncd_config import load_config
from ocr_mech.config import save
from ocr_mech.data.server import (
    limit_per_task,
    read_rows,
    render_suite,
    validate_manifest,
    write_rows,
)
from ocr_mech.experiments.matrix import bind_run, choose, merge, plan, worker
from ocr_mech.metrics.formula_metrics import formula_canon_cer

ROOT = Path(__file__).resolve().parents[1]


def prepare(cfg, args, suite, matrix, count):
    root = Path(cfg["bench_root"]).resolve()
    spec = cfg["suites"][suite]
    manifest = root / spec["manifest"]
    excludes = [root / path for path in spec.get("exclude", [])]
    for name in matrix:
        if "training_manifest" in cfg["models"][name]:
            excludes.append(Path(cfg["models"][name]["training_manifest"]))
    dest = Path(args.output_root or cfg["output_root"]) / suite
    if args.limit_per_task:
        dest /= f"per_task_{args.limit_per_task}"
    if not manifest.is_file() and not args.merge_only and not args.dry_run:
        if "generate" in spec:
            render_suite(manifest, root, spec["generate"])
        elif "build" in spec:
            from build_full_benchmark import build_from_config

            build = Path(spec["build"])
            if root != (ROOT / "data/benchmarks").resolve():
                raise ValueError("Prebuild custom manifests when overriding bench_root")
            if not (ROOT / load_config(build)["manifest"]).exists():
                build_from_config(build)
    if not manifest.is_file() and args.dry_run:
        print(f"{suite}: missing {manifest}, builder={spec.get('generate') or spec.get('build')}")
        return
    rows = validate_manifest(manifest, root, excludes, check_images=not args.merge_only)
    rows = limit_per_task(rows, args.limit_per_task)
    print(
        f"{suite}: {len(rows)} samples {dict(Counter(r['task'] for r in rows))}, "
        f"{sum(map(len, matrix.values())) * len(rows)} predictions -> {dest}",
        flush=True,
    )
    if args.dry_run:
        return
    snapshot = dest / "manifest.jsonl"
    if snapshot.exists():
        if read_rows(snapshot) != rows:
            raise ValueError(f"Inputs changed in {snapshot}. Choose another --output-root")
    elif not args.merge_only:
        write_rows(snapshot, rows)
    if not args.prepare_only:
        for name, methods in matrix.items():
            bind_run(dest / name, cfg, name, methods, snapshot, count, args.merge_only)
    return dest, snapshot


def score(manifest, path, baseline, arch):
    sc = scoring.evaluate(manifest, path, baseline)
    preds = {p["sample_id"]: p for p in read_rows(path)}
    formulas = []
    text = {"Q2_normal_clear": [], "Q3_degraded_normal": []}
    events = {}
    for row in read_rows(manifest):
        pred = preds[row["sample_id"]]["pred"]
        if row["task"] == "text" and row["quadrant"] in text:
            text[row["quadrant"]].append(scoring.cer(row["gt"], pred, row.get("lang", "zh")))
        if row["task"] == "formula" and row.get("gt"):
            formulas.append(formula_canon_cer(row["gt"], pred))
        if row["source"].startswith("context_") and (row["task"] != "table" or arch == "paddle"):
            from ocr_mech.metrics.context import event

            counts = events.setdefault(row["kind"], {"correct": 0, "n": 0})
            counts["correct"] += int(event(row, pred) == row["x"])
            counts["n"] += 1
    sc["context"] = events
    sc["text_cer"] = {k: sum(v) / len(v) if v else None for k, v in text.items()}
    sc["Q_formula"] = dict(
        n=len(formulas),
        exact=formulas.count(0),
        canon_cer=sum(formulas) / len(formulas) if formulas else None,
    )
    sc["at_limit"] = sum(p["at_limit"] for p in preds.values())
    save(path.with_suffix(".score.json"), sc)
    return sc


def summarize(cfg, matrix, suites, count, root):
    scoring.compute_teds = lru_cache(maxsize=8192)(scoring.compute_teds)
    results = []
    for dest, manifest in suites:
        rows = read_rows(manifest)
        for name, methods in matrix.items():
            folder = dest / name
            paths = {m: merge(folder, m, rows, count) for m in methods}
            for method, path in paths.items():
                base = paths["baseline"] if method != "baseline" else None
                sc = score(manifest, path, base, cfg["models"][name]["arch"])
                q1 = sc["Q1_faithful"]["total"]
                q2 = sc["Q2_normal_clear"]["total"]
                q3 = sc["Q3_degraded_normal"]["total"]
                tbl = sc["Q_table_teds"]["total"]
                speed = sc["Q4_efficiency"]
                results.append(
                    dict(
                        suite=str(dest.relative_to(root)),
                        model=name,
                        method=method,
                        n=len(rows),
                        spans=q1["spans"],
                        recall=q1["faithful_recall"] if q1["spans"] else None,
                        clear_cer=q2["mean_cer"] if q2["n"] else None,
                        degraded_cer=q3["mean_cer"] if q3["n"] else None,
                        clear_text_cer=sc["text_cer"]["Q2_normal_clear"],
                        degraded_text_cer=sc["text_cer"]["Q3_degraded_normal"],
                        tables=tbl["n"],
                        teds=tbl["mean_teds"],
                        teds_s=tbl["mean_teds_s"],
                        formulas=sc["Q_formula"]["n"],
                        formula_cer=sc["Q_formula"]["canon_cer"],
                        at_limit=sc["at_limit"],
                        latency_s=speed["mean_latency_s"],
                        ratio=speed["latency_ratio_vs_base"] if base else 1.0,
                    )
                )
    with (root / "summary.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    lines = ["| " + " | ".join(results[0]) + " |", "|" + "---|" * len(results[0])]
    for r in results:
        lines.append(
            "| "
            + " | ".join(
                "-" if v is None else str(round(v, 5)) if isinstance(v, float) else str(v)
                for v in r.values()
            )
            + " |"
        )
    (root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print(f"{len(results)} comparisons saved in {root}/summary.csv and summary.md")


def add_adapters(cfg, matrix, lora_root):
    """Each training mode is an additional frozen model, with its own cache and baseline."""
    for name, methods in list(matrix.items()):
        spec = cfg["models"][name]
        if spec["arch"] != "paddle":
            raise ValueError("--lora-root requires Paddle models")
        dirs = sorted((lora_root / name).glob("*/final_adapter"))
        if not dirs:
            raise FileNotFoundError(f"No final adapters in {lora_root / name}")
        for adapter in dirs:
            run = adapter.parent
            trained = load_config(run / "resolved_config.yaml")
            if trained["model"]["path"] != spec["path"]:
                raise ValueError(f"Base model mismatch for {run}")
            key = name + "-" + run.name
            if key in cfg["models"]:
                raise ValueError(f"Duplicate model {key}")
            cfg["models"][key] = dict(
                spec, adapter=str(adapter), training_manifest=str(run / "training.jsonl")
            )
            matrix[key] = methods


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument("--models", help="Comma-separated model keys")
    parser.add_argument("--suites", default="smoke", help="Comma-separated suite keys")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--methods", help="Comma-separated method keys. Includes baseline.")
    selection.add_argument("--preset", default="core", help="Method preset or all")
    parser.add_argument("--limit-per-task", type=int, default=0)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument(
        "--lora-root", type=Path, help="Also test <root>/<model>/<mode>/final_adapter"
    )
    parser.add_argument("--gpus", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument("--dry-run", action="store_true")
    stages.add_argument("--prepare-only", action="store_true")
    stages.add_argument("--merge-only", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    cfg = load_config(args.config)
    gpus = [v.strip() for v in args.gpus.split(",")]
    if not all(gpus) or len(gpus) != len(set(gpus)) or args.limit_per_task < 0:
        parser.error("Use distinct GPU IDs and a nonnegative --limit-per-task")
    matrix = plan(cfg, args.models, args.methods, args.preset)
    if args.lora_root:
        add_adapters(cfg, matrix, args.lora_root)
    paths = {name: cfg["models"][name]["path"] for name in matrix}
    union = set().union(*matrix.values())
    for name, methods in matrix.items():
        skipped = sorted(union.difference(methods))
        if skipped:
            print(f"{name} incompatible, skipping {', '.join(skipped)}")
    print(json.dumps(dict(gpus=gpus, models=paths, matrix=matrix), indent=2), flush=True)
    suites = [
        prepare(cfg, args, suite, matrix, len(gpus)) for suite in choose(args.suites, cfg["suites"])
    ]
    if args.dry_run or args.prepare_only:
        return
    if not args.merge_only:
        ctx = multiprocessing.get_context("spawn")
        workers = [
            ctx.Process(target=worker, args=(cfg, matrix, suites, i, len(gpus), gpu))
            for i, gpu in enumerate(gpus)
        ]
        try:
            for process in workers:
                process.start()
            for process in workers:
                process.join()
            if any(p.exitcode for p in workers):
                raise SystemExit("Shard failure. Skipping merge. Rerun the same command to resume.")
        finally:
            for process in workers:
                if process.is_alive():
                    process.terminate()
                    process.join()
    summarize(cfg, matrix, suites, len(gpus), args.output_root or Path(cfg["output_root"]))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Rebuild a dataset report from a completed matrix run without models, images or GPU."""

import argparse
import csv
import json
import os
from pathlib import Path
import re

import yaml
from run_matrix import summarize
from ocr_mech.config import digest, read


def rebuild(root, experiment=None):
    if experiment is None:
        with (root / "summary.csv").open(encoding="utf8") as stream:
            experiment = next(csv.DictReader(stream))["experiment_id"]
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", experiment):
        raise ValueError("Invalid experiment id")
    archive = root / "experiments" / experiment
    record = read(archive / "experiment.json")
    config = archive / "resolved.yaml"
    if record["status"] != "completed" or record["stage"] not in ("evaluate", "merge"):
        raise ValueError(f"Not a completed evaluation: {archive}")
    if record["id"] != experiment or digest(config) != record["config_sha256"]:
        raise ValueError(f"Configuration changed in {archive}")
    cfg = yaml.safe_load(config.read_text(encoding="utf8"))
    trace = dict(
        experiment_id=experiment,
        config_sha256=record["config_sha256"],
        config_path=str(config.resolve()),
    )
    existing = {}
    suites = {}
    with (archive / "summary.csv").open(encoding="utf8") as stream:
        for row in csv.DictReader(stream):
            if row["experiment_id"] != experiment or row["config_sha256"] != trace["config_sha256"]:
                raise ValueError("Summary and configuration do not match")
            suite = row["suite"]
            dest = root / suite
            if not dest.resolve().is_relative_to(root.resolve()):
                raise ValueError(f"Invalid suite path: {suite}")
            suites[suite] = (dest, dest / "manifest.jsonl")
            key = suite, row["model"], row["method"]
            existing.setdefault(key, set()).update(row["prediction_runs"].split(","))
    if {Path(k).parts[0] for k in suites} != record["datasets"].keys():
        raise ValueError("Incomplete suite list in archived summary")
    for suite, (_, manifest) in suites.items():
        meta = record["datasets"][Path(suite).parts[0]]
        if digest(manifest) != meta["selected_sha256"]:
            raise ValueError(f"Selected samples changed: {manifest}")
    expected = {
        (s, m, k) for s in suites for m, methods in record["matrix"].items() for k in methods
    }
    if expected != existing.keys():
        raise ValueError("Incomplete model or method list in archived summary")
    folder = root / "reports" / experiment
    summarize(
        cfg,
        record["matrix"],
        suites.values(),
        None,
        root,
        trace,
        folder,
        existing={key: sorted(ids) for key, ids in existing.items()},
    )
    return folder


def rebuild_all(root):
    """Only publish results that still match the archived experiment."""
    entries = (root / "experiments.jsonl").read_text(encoding="utf8").splitlines()
    lines = ["# 分数据集评测报告", "", "| 实验 | 套件 | 数据集 | 下载 |", "|---|---|---|---|"]
    failed = []
    for entry in reversed(entries):
        item = json.loads(entry)
        if item["status"] != "completed" or item["stage"] not in ("evaluate", "merge"):
            continue
        uid = item["id"]
        print(f"Rebuilding {uid}", flush=True)
        try:
            folder = rebuild(root, uid)
        except (OSError, ValueError, KeyError) as exc:
            failed.append(f"{uid} · {exc}")
            continue
        with (folder / "summary.csv").open(encoding="utf8") as stream:
            rows = list(csv.DictReader(stream))
        suites = "、".join(dict.fromkeys(r["suite"] for r in rows))
        labels = "、".join(dict.fromkeys(r["dataset"] for r in rows)).replace("|", r"\|")
        lines.append(
            f"| [{uid}]({uid}/summary.md) | {suites} | {labels} | "
            f"[分数据集]({uid}/summary.csv) · [分任务]({uid}/by_task.csv) |"
        )
    if failed:
        lines.extend(["", "## 未能核对的实验", "", *failed])
    index = root / "reports/index.md"
    index.parent.mkdir(exist_ok=True)
    index.write_text("\n".join(lines) + "\n", encoding="utf8")
    print(f"Report index: {index}")
    if failed:
        raise SystemExit(f"{len(failed)} archived runs could not be verified. See {index}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("runs/server"))
    parser.add_argument("--no-progress", action="store_true", help="Hide progress bars")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--all", action="store_true", help="Report all completed evaluations and merges"
    )
    selection.add_argument("--experiment", help="Experiment ID, defaults to the latest summary")
    args = parser.parse_args()
    if args.no_progress:
        os.environ["OCR_PROGRESS"] = "0"
    if args.all:
        rebuild_all(args.output_root)
    else:
        rebuild(args.output_root, args.experiment)

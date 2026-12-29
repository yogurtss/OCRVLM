#!/usr/bin/env python3
"""Pair previous text-only historical replays with this run's direct Paddle 1.8 decisions."""

from __future__ import annotations

import argparse
from collections import defaultdict
from math import isclose
from pathlib import Path

from audit_public_history import FILES
from run_hncd_config import load_config
from score_dataset_metrics import history, matrix_data
from ocr_mech.config import digest, read, save
from ocr_mech.metrics.dataset_scores import DATASETS, OMNI, REAL, compare, evaluate
from ocr_mech.metrics.mini_cases import ARCHIVE, archive_groups
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs
from ocr_mech.report.evidence_tables import read_csv, write_table


METHODS = ("baseline", "document_fusion", "document_fusion_frame")


def pair_regions(earlier, current):
    """Require the exact same documents, references, pages and image paths."""
    a = {r["sample_id"]: r for r in earlier}
    b = {r["sample_id"]: r for r in current}
    if len(a) != len(earlier) or len(b) != len(current) or a.keys() != b.keys():
        raise ValueError("Unexpected historical sample IDs")
    for key in a:
        for field in ("group_id", "gt", "source", "task", "image"):
            if a[key][field] != b[key][field]:
                raise ValueError(f"Changed {field} at {key}")
    return list(a.values())


def check_score(scores, old):
    for name in ("metric", "dataset", "task", "n", "groups"):
        if str(scores[name]) != old[name]:
            raise ValueError(f"Different archived {name}")
    cols = [old["metric"]]
    if old["task"] == "table":
        cols.extend(["teds_s", "table_edit"])
    for name in cols:
        if not isclose(scores[name], float(old[name]), rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"Different archived score for {name}")
    return len(cols)


def compare_previous(rows, systems, current, previous, scorer, *, baseline_only=False):
    groups = defaultdict(list)
    for row in rows:
        key = row["sample_id"]
        old = systems["baseline"][key]
        new = current["baseline"][key]
        if any(old[k] != new[k] for k in ("pred", "n_tokens", "at_limit")):
            raise ValueError(f"Different historical baseline at {key}")
        if len(new["token_ids"]) != new["n_tokens"]:
            raise ValueError("Missing native generated IDs")
        groups[DATASETS[row["source"]], row["task"]].append(row)
    for (dataset, task), batch in groups.items():
        for method in METHODS:
            before = evaluate(batch, systems[method], scorer)
            row = previous[dataset, task, method]
            checked = check_score(before[0], row)
            metric = row["metric"]
            score = before[0][metric]
            item = dict(
                dataset=dataset, task=task, method=method, n=len(batch),
                metric=metric, checked=checked, published=float(row[metric]), replay=score,
            )
            if not baseline_only or method == "baseline":
                after = evaluate(batch, current[method], scorer)
                ids = [r["sample_id"] for r in batch]
                changes = sum(systems[method][k]["pred"] != current[method][k]["pred"] for k in ids)
                result = compare(before, after, interval=True)
                item.update(direct=after[0][metric], changed=changes)
                item.update({k: result[k] for k in (
                    "delta", "wins", "losses", "rescued", "harmed", "ci_low", "ci_high"
                )})
            yield item


def run(args, inputs):
    cfg = load_config(args.config)
    bench = Path(cfg["bench_root"])
    old_rows, systems = history(cfg, args.replay, args.legacy)
    for suite, filename in FILES.items():
        if suite == "cf_lock":
            continue
        inputs[str(bench / filename)] = digest(bench / filename)
        path = args.legacy / suite / "paddleocr_vl18" / "baseline.jsonl"
        inputs[str(path)] = digest(path)
    for method in ("span_fusion", "span_lines", "cover_lines", "view_fusion"):
        file = args.replay / "paddle18" / method / "replay.json"
        inputs[str(file)] = digest(file)
        inputs[str(file.with_suffix(".jsonl"))] = read(file)["output_sha256"]
    rows, current = matrix_data(args.matrix, "paddle18", ARCHIVE, bench, inputs)
    regions = [
        r for r in archive_groups(rows) if DATASETS.get(r["source"]) in (OMNI, REAL)
    ]
    shared = pair_regions(old_rows, regions)
    if len(shared) != 499:
        raise ValueError("Incomplete 499-region comparison")
    published = {}
    for row in read_csv([args.published]):
        if (row["model"], row["cohort"], row["part"]) != ("paddle18", "history", "all"):
            continue
        if row["protocol"] not in ("v15", "v16") or row["method"] not in METHODS:
            continue
        key = row["dataset"], row["task"], row["method"]
        if key in published:
            raise ValueError("Ambiguous published score")
        published[key] = row
    if len(published) != 18:
        raise ValueError("Missing published comparisons")
    yield from compare_previous(
        shared, systems, current, published, upstream_pairs(args.upstream_root),
        baseline_only=args.baseline_only,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--matrix", type=Path, required=True)
    p.add_argument("--replay", type=Path, default=Path("runs/tri_audit/transfer"))
    p.add_argument("--legacy", type=Path, default=Path("runs/ds_dcd_lockbox"))
    p.add_argument("--upstream-root", type=Path, required=True)
    p.add_argument("--baseline-only", action="store_true", help="Skip direct old-method predictions")
    p.add_argument("--published", type=Path,
                   default=Path("docs/records/2026-12-26-dataset-scores.csv"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    inputs = {str(path): digest(path) for path in (args.config, args.published, __file__)}
    print(write_table(run(args, inputs), args.output), "method and region comparisons")
    save(args.output.with_suffix(".inputs.json"), dict(
        inputs=inputs, revisions=REVISIONS, baseline_only=args.baseline_only,
        output_sha256=digest(args.output),
    ))

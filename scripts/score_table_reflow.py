#!/usr/bin/env python3
"""Recompute paired table scores for conservative reflow and notation checks."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from score_public_mini import paired
from ocr_mech.config import digest, save
from ocr_mech.data.server import read_rows
from ocr_mech.interventions import table_reflow
from ocr_mech.metrics.mini_cases import archive_groups
from ocr_mech.metrics.dataset_scores import DATASETS, OMNI, REAL, compare, evaluate
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs


def results(matrix, suites, model, inputs, metric, archive):
    groups = defaultdict(list)
    systems = defaultdict(dict)
    details = []
    for suite in suites:
        root = matrix / suite
        manifest = root / "manifest.jsonl"
        rows = read_rows(manifest)
        inputs[str(manifest)] = digest(manifest)
        tables = {}
        for system in ("baseline", "document_evidence", "document_extent"):
            path = root / model / (system + ".jsonl")
            tables[system] = paired(path, rows)
            inputs[str(path)] = digest(path)
        if archive:
            rows = archive_groups(rows)
        for r in rows:
            if r["task"] != "table" or DATASETS.get(r["source"]) not in (OMNI, REAL):
                continue
            sid = r["sample_id"]
            if sid in systems["baseline"]:
                raise ValueError("Tables are not disjoint")
            ref = tables["baseline"][sid]
            old = ref["pred"]
            # Two historical sources map to the same OmniDocBench table protocol.
            # Group on the published dataset key, as in score_scope_review.
            dataset = DATASETS[r["source"]]
            groups[suite, dataset].append(r)
            if archive:
                groups["archive", dataset].append(r)
            systems["baseline"][sid] = ref
            for name in ("document_evidence", "document_extent"):
                entry = tables[name][sid]
                new = entry["pred"]
                systems[name][sid] = entry
                if new != old:
                    before = metric(DATASETS[r["source"]], "table", r["gt"], old)
                    after = metric(DATASETS[r["source"]], "table", r["gt"], new)
                    details.append(
                        dict(
                            model=model,
                            suite=suite,
                            sample_id=sid,
                            method=name,
                            route=entry["route"],
                            reason=entry.get("reason", ""),
                            teds=before[0],
                            candidate=after[0],
                            structure_before=before[1],
                            structure_after=after[1],
                            **table_reflow.differences(old, new),
                        )
                    )
                keep = entry.get("route") not in {"grid", "extent"}
                for k, v in table_reflow.controls(old, new).items():
                    systems[name + "_" + k][sid] = dict(pred=new if keep else v)
    scores = []
    for (group, dataset), selected in groups.items():
        scored = {k: evaluate(selected, v, metric) for k, v in systems.items()}
        for name, outcome in scored.items():
            for ref in ["baseline"] + [
                k for k in ("document_evidence", "document_extent") if name.startswith(k + "_")
            ]:
                stats = compare(scored[ref], outcome, interval=True)
                if stats["dataset"] != dataset:
                    raise ValueError("Inconsistent table source")
                changed = sum(
                    systems[name][r["sample_id"]]["pred"] != systems[ref][r["sample_id"]]["pred"]
                    for r in selected
                )
                scores.append(
                    dict(
                        cohort=group,
                        model=model,
                        reference=ref,
                        method=name,
                        changed=changed,
                        **stats,
                    )
                )
    if not scores:
        raise ValueError("No eligible tables")
    return scores, details


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--matrix", type=Path, required=True)
    p.add_argument("--suites", nargs="+", required=True)
    p.add_argument("--models", nargs="+", default=["paddle18", "paddle16", "ovis"])
    p.add_argument("--upstream-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--archive", action="store_true")
    args = p.parse_args()
    metric = upstream_pairs(args.upstream_root)
    inputs = dict(revisions=REVISIONS, decision=digest(table_reflow.__file__), driver=digest(__file__))
    summary, changes = [], []
    for model in args.models:
        stats, edits = results(args.matrix, args.suites, model, inputs, metric, args.archive)
        summary.extend(stats)
        changes.extend(edits)
        print(model, len(stats), len(edits), flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    for path, records in (
        (args.output, summary),
        (args.output.with_suffix(".changes.csv"), changes),
    ):
        if not records:
            continue
        with path.open("w", encoding="utf8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(records[0]))
            w.writeheader()
            w.writerows(records)
    save(args.output.with_suffix(".inputs.json"), inputs)


if __name__ == "__main__":
    main()

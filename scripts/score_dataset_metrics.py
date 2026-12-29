#!/usr/bin/env python3
"""Rescore paired OCR predictions by dataset, without loading models or reading server suites."""

import argparse
import csv
import sys
from collections import defaultdict
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from compare_frozen_history import collect, replay
from compare_span_rules import PREVIOUS
from run_hncd_config import load_config
from score_lines import controls
from score_public_mini import paired

from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.interventions.document_fusion import from_components
from ocr_mech.interventions.table_caption import protect_headers
from ocr_mech.metrics.dataset_scores import (
    CASIA,
    DATASETS,
    OMNI,
    REAL,
    VIS,
    compare,
    evaluate,
    matrix_pair,
)
from ocr_mech.metrics.omni_upstream import REVISIONS, prepare, upstream_pairs

COHORTS = {
    "lines_726": PREVIOUS,
    "lines_183": ["vis_extent", "hwdb_extent"],
    "vis_cover": ["vis_cover"],
    "vis_dev": ["vis_dev"],
    "vis_reserve": ["vis_reserve"],
    "public_test": ["public_test"],
    "public_dev": ["public_dev"],
    "screen_check": ["screen_check"],
    "screen_repeat": ["screen_repeat"],
    "hme_dev": ["hme_dev"],
    "hme_check": ["hme_check"],
    "hme_all": ["hme_dev", "hme_check"],
}
INTERVALS = {
    "cover_lines",
    "document_fusion",
    "view_fusion",
    "span_whole",
    "span_fusion",
    "cover_native",
}


def history(cfg, archive, legacy):
    """Read the same 499 historical regions as compare_frozen_history.py (Paddle 1.8)."""
    root = Path(cfg["bench_root"])
    rows, systems, hashes = collect(
        root, legacy, "paddleocr_vl18", cfg["runtime"]["max_new_tokens"]
    )
    rows = [r for r in rows if r["source"] != "viscgec"]
    ids = {r["sample_id"] for r in rows}
    if len(rows) != len(ids):
        raise ValueError("Duplicated historical rows")
    # ds_dcd has no predictions for one historical split. Never fill them with baseline.
    systems = {n: {k: p[k] for k in ids} for n, p in systems.items() if ids <= p.keys()}
    for name in ("span_fusion", "span_lines", "view_fusion", "cover_lines"):
        systems[name] = replay(
            rows,
            systems["baseline"],
            cfg,
            "paddle18",
            root,
            archive / "paddle18" / name,
            hashes,
            "cpu",
            False,
            name,
        )
    systems["document_fusion"] = from_components(
        root,
        rows,
        systems["baseline"],
        systems["cover_lines"],
        systems["view_fusion"],
        cfg["methods"]["cover_lines"],
        cfg["methods"]["view_fusion"],
        cfg["optional_methods"]["document_fusion"],
    )
    systems["document_fusion_frame"] = protect_headers(
        root, rows, systems["baseline"], systems["document_fusion"]
    )
    return rows, systems


def matrix_data(matrix, model, suites, bench, inputs):
    """Join complete output files by sample ID. Never pool different model or method settings."""
    folders = [matrix / suite / model for suite in suites]
    if any(not (f / "run.json").exists() for f in folders):
        return None
    rows, params, identity = [], {}, None
    systems = defaultdict(dict)
    shared = set.intersection(
        *[{p.stem for p in f.glob("*.jsonl") if ".shard" not in p.name} for f in folders]
    )
    if "baseline" not in shared:
        raise ValueError(f"No complete baseline for {folders}")
    for folder in folders:
        run = read(folder / "run.json")
        path = folder.parent / "manifest.jsonl"
        inputs[str(path)] = digest(path)
        if inputs[str(path)] != run["manifest_sha256"]:
            raise ValueError(f"Stale manifest for {folder}")
        batch = read_rows(path)
        if not batch:
            raise ValueError(f"Empty manifest {path}")
        rows.extend(batch)
        params = {m: run["methods"][m] for m in sorted(shared)}
        spec = run["model"], run["runtime"], run["seed"], run.get("local_weights"), params
        if identity is not None and spec != identity:
            raise ValueError(f"Changed run configuration for {folders}")
        identity = spec
        inputs[str(folder / "run.json")] = digest(folder / "run.json")
        for name in params:
            file = folder / (name + ".jsonl")
            inputs[str(file)] = digest(file)
            records = paired(file, batch)
            if systems[name].keys() & records.keys():
                raise ValueError("Overlapping samples within one cohort")
            systems[name].update(records)
    if rows[0]["source"] in ("viscgec", "casia_hwdb2"):
        methods = {k: v for k, v in systems.items() if k in ("cover_lines", "span_fusion")}
        extra = controls(methods, params, systems["baseline"])
        for name in ("cover_native", "span_whole", "span_first", "span_map_content"):
            if name in extra:
                systems[name] = extra[name]
    if "document_fusion" in systems and any(r["task"] == "table" for r in rows):
        systems["document_fusion_frame"] = protect_headers(
            bench, rows, systems["baseline"], systems["document_fusion"]
        )
    return rows, systems


def buckets(rows):
    """Keep development, holdouts, paired photos, tasks and source datasets distinct."""
    parts = defaultdict(list)
    for r in rows:
        ds, task = DATASETS[r["source"]], r["task"]
        parts[ds, task, "all"].append(r)
        if ds == VIS:
            kind = r["meta"]["kind"]
            tier = {"typo": "target", "other_gec": "other_gec"}.get(kind, "ordinary")
            parts[ds, task, "orig_" + r["meta"]["orig_split"]].append(r)
        else:
            tier = r.get("tier")
        if tier:
            parts[ds, task, tier].append(r)
    return parts


def first_line_only(old, new):
    """Retrospective diagnostic. Replay only a one-line prefix insertion or deletion."""
    diff = new.count("\n") - old.count("\n")
    if diff == -1:
        return old.partition("\n")[2]
    if diff == 1:
        return new.partition("\n")[0] + "\n" + old
    return old


def _contrast(key, ids, predictions, scored, name, ref, interval):
    changed = sum(predictions[name][k]["pred"] != predictions[ref][k]["pred"] for k in ids)
    return dict(
        **key, method=name, changed=changed, **compare(scored[ref], scored[name], interval=interval)
    )


def report(model, cohort, rows, systems, upstream, comparisons):
    for (ds, task, part), batch in buckets(rows).items():
        ids = [r["sample_id"] for r in batch]
        scorers = [("dataset", matrix_pair)]
        if ds in {OMNI, REAL}:
            scorers = [("matrix", matrix_pair)]
            if upstream is not None:
                scorers.append(("v15" if ds == REAL else "v16", upstream))
        for protocol, pair in scorers:
            predictions = systems.copy()
            scored = {m: evaluate(batch, p, pair) for m, p in predictions.items()}
            key = {"model": model, "cohort": cohort, "protocol": protocol, "part": part}

            contrast = partial(_contrast, key, ids, predictions, scored)
            for name in systems:
                yield contrast(name, "baseline", part == "all" and name in INTERVALS)
            if part != "all" or protocol == "matrix":
                continue
            if ds in {VIS, CASIA}:
                method = "cover_lines"
                refs = ("span_whole", "span_first", "span_fusion", "cover_native")
            else:
                method = "document_fusion"
                refs = ("cover_lines", "view_fusion")
            if method not in systems:
                continue
            for ref in refs:
                if ref in systems:
                    comparisons.append(dict(reference=ref, **contrast(method, ref, True)))
            if ds == REAL and task == "text":
                predictions["first_line_only"] = {
                    k: {
                        "pred": first_line_only(
                            systems["baseline"][k]["pred"], systems[method][k]["pred"]
                        )
                    }
                    for k in ids
                }
                scored["first_line_only"] = evaluate(batch, predictions["first_line_only"], pair)
                comparisons.append(
                    dict(reference="baseline", **contrast("first_line_only", "baseline", True))
                )
                comparisons.append(
                    dict(reference="first_line_only", **contrast(method, "first_line_only", True))
                )


def write_csv(path, results):
    if not results:
        raise ValueError("No matching predictions")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for record in results for k in record))
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, default=Path("runs/tri_audit/matrix"))
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument("--legacy", type=Path, default=Path("runs/ds_dcd_lockbox"))
    parser.add_argument(
        "--archive", type=Path, help="Include verified historical Paddle 1.8 replays"
    )
    parser.add_argument("--models", nargs="+", default=["paddle18"])
    parser.add_argument("--cohorts", nargs="+", choices=COHORTS, default=list(COHORTS))
    parser.add_argument("--upstream-root", type=Path, help="Directory containing v15/ and v16/")
    parser.add_argument("--fetch", action="store_true", help="Prepare pinned upstream files")
    parser.add_argument("--output", type=Path, default=Path("runs/dataset_scores"))
    args = parser.parse_args()
    if args.fetch:
        if not args.upstream_root:
            parser.error("--fetch requires --upstream-root")
        prepare(args.upstream_root)
    upstream = upstream_pairs(args.upstream_root) if args.upstream_root else None
    cfg = load_config(args.config)
    bench = Path(cfg["bench_root"])
    results, inputs, comparisons = [], {}, []
    for model in args.models:
        for label in args.cohorts:
            batch = matrix_data(args.matrix, model, COHORTS[label], bench, inputs)
            if batch is None:
                print("Unavailable:", model, label, flush=True)
                continue
            rows, systems = batch
            print(model, label, len(rows), len(systems), flush=True)
            results.extend(report(model, label, rows, systems, upstream, comparisons))
        if model == "paddle18" and args.archive:
            rows, systems = history(cfg, args.archive, args.legacy)
            print(model, "history", len(rows), len(systems), flush=True)
            results.extend(report(model, "history", rows, systems, upstream, comparisons))
            for name in ("span_fusion", "span_lines", "view_fusion", "cover_lines"):
                file = args.archive / model / name / "replay.json"
                inputs[str(file)] = digest(file)
    write_csv(args.output / "scores.csv", results)
    if comparisons:
        write_csv(args.output / "comparisons.csv", comparisons)
    save(
        args.output / "inputs.json",
        {
            "config": digest(args.config),
            "inputs": inputs,
            "upstream": REVISIONS if upstream else None,
        },
    )
    print("Scores", len(results), args.output)


if __name__ == "__main__":
    main()

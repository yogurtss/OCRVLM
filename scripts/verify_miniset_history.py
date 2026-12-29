#!/usr/bin/env python3
"""Check previously published baseline and comparator metrics on frozen local matrices."""

from argparse import ArgumentParser
from collections import defaultdict
from math import isclose
from pathlib import Path

from run_hncd_config import load_config
from score_dataset_metrics import COHORTS, matrix_data
from ocr_mech.config import digest, save
from ocr_mech.metrics.dataset_scores import DATASETS, OMNI, REAL, compare, evaluate, matrix_pair
from ocr_mech.metrics.mini_cases import ARCHIVE, archive_groups
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs
from ocr_mech.report.evidence_tables import read_csv, write_table
from ocr_mech.report.minisets import LINES


METHODS = ("baseline", "cover_lines", "document_fusion", "document_fusion_frame")
GROUPS = ("lines_726", "lines_183", "vis_cover", "vis_dev", "vis_reserve",
          "history", "public_dev", "public_test", "screen_check", "screen_repeat",
          "hme_dev", "hme_check", "hme_all")
KEY = ("model", "cohort", "dataset", "task", "protocol", "method")


def published(rows):
    index = {}
    for r in rows:
        if r["method"] not in METHODS or r["part"] != "all" or r["protocol"] == "matrix":
            continue
        key = tuple(r[k] for k in KEY)
        if r["cohort"] not in GROUPS or key in index:
            raise ValueError(f"Unexpected or duplicate historical key {key}")
        if r["protocol"] != {OMNI: "v16", REAL: "v15"}.get(r["dataset"], "dataset"):
            raise ValueError(f"Different document protocol {key}")
        index[key] = r
    return index


def match(old, result):
    for k in ("dataset", "task", "metric", "n", "groups", "pages", "chars"):
        if old.get(k, "") != str(result.get(k, "")):
            raise ValueError(f"Different denominator or metric for {k}")
    metric = old["metric"]
    changed = [
        k for k, v in result.items()
        if k not in ("dataset", "metric", "task", "n", "groups", "chars", "pages")
        and not isclose(float(v), float(old[k]), rel_tol=0, abs_tol=1e-12)
    ]
    return dict(
        **{k: old[k] for k in (*KEY, "n", "groups", "metric")},
        published=old[metric], measured=result[metric],
        delta=result[metric] - float(old[metric]), matched=int(metric not in changed),
        all_matched=int(not changed), changed_fields=" ".join(changed),
    )


def run(args, inputs):
    selected = published(read_csv([args.published]))
    if len(selected) != 135:
        raise ValueError("Expected 135 full-set historical comparisons")
    cfg = load_config(args.config)
    bench = Path(cfg["bench_root"])
    upstream = upstream_pairs(args.upstream_root)
    by_group = defaultdict(list)
    for key, r in selected.items():
        if r["cohort"] in args.cohorts:
            by_group[key[:2]].append(r)
    for (model, cohort), expected in by_group.items():
        folder = "legacy" if cohort == "history" else "history" if cohort in LINES else "docs"
        suites = ARCHIVE if cohort == "history" else COHORTS[cohort]
        rows, systems = matrix_data(args.root / folder, model, suites, bench, inputs)
        if cohort == "history":
            rows = archive_groups(rows)
        batches = defaultdict(list)
        for row in rows:
            batches[DATASETS.get(row["source"]), row["task"]].append(row)
        scores = {}
        for old in expected:
            ds, task, method = (old[k] for k in ("dataset", "task", "method"))
            batch = batches[ds, task]
            scorer = upstream if ds in {OMNI, REAL} else matrix_pair
            for name in ("baseline", method):
                if (ds, task, name) not in scores:
                    scores[ds, task, name] = evaluate(batch, systems[name], scorer)
            result = compare(scores[ds, task, "baseline"], scores[ds, task, method])
            result["changed"] = sum(
                systems[method][r["sample_id"]]["pred"] != systems["baseline"][r["sample_id"]]["pred"]
                for r in batch
            )
            yield match(old, result)
        print(model, cohort, len(expected), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/evidence"))
    p.add_argument("--upstream-root", type=Path, required=True)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--published", type=Path, default=Path("docs/records/2026-12-26-dataset-scores.csv"))
    p.add_argument("--cohorts", nargs="+", choices=GROUPS, default=GROUPS)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    inputs = {str(f): digest(f) for f in (__file__, args.config, args.published)}
    records = list(run(args, inputs))
    print(write_table(records, args.output), "rows,", sum(r["matched"] for r in records),
          "matched primary scores,", sum(r["all_matched"] for r in records), "matched all fields")
    save(args.output.with_suffix(".inputs.json"), dict(
        inputs=inputs, revisions=REVISIONS, output_sha256=digest(args.output),
    ))

#!/usr/bin/env python3
"""Score fixed formula pairs via the optional OmniDocBench v1.6 CDM renderer.

Run only on reviewed local formulas in an isolated, offline environment.
The results are block scores. The page matcher and alternative predictions are not used.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
from collections import defaultdict
from functools import partial
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

from score_dataset_metrics import matrix_data

from ocr_mech.config import digest, read, save
from ocr_mech.interventions.document_extent import select
from ocr_mech.metrics import formula_cdm as cdm
from ocr_mech.metrics.dataset_scores import DATASETS, OMNI, REAL
from ocr_mech.metrics.evidence import grid_controls
from ocr_mech.metrics.mini_cases import ARCHIVE, archive_groups


def predictions(args, inputs, strip_tags):
    for suite in args.suites:
        for model in args.models:
            suites = list(ARCHIVE) if suite == "archive" else [suite]
            layer = matrix_data(args.matrix, model, suites, args.bench, inputs)
            if layer is None:
                raise FileNotFoundError(f"Missing {suite} outputs for {model}")
            rows, methods = layer
            if suite == "archive":
                rows = archive_groups(rows)
            params = read(args.matrix / suites[0] / model / "run.json")["methods"]
            baseline = methods["baseline"]
            reviewed = methods["document_evidence"]
            margin = params["document_evidence"]["grid"]["margin"]
            controls = grid_controls(baseline, reviewed, margin)
            buckets = defaultdict(list)
            for item in rows:
                dataset = DATASETS.get(item["source"])
                if item["task"] != "formula" or dataset not in (OMNI, REAL):
                    continue
                key = item["sample_id"]
                gt = cdm.normalize(item["gt"], strip_tags)
                systems = {
                    "baseline": baseline[key]["pred"],
                    "document_evidence": reviewed[key]["pred"],
                    "document_guard": controls["document_guard"][key]["pred"],
                    "take_alternate": controls["take_alternate"][key]["pred"],
                }
                if args.extent:
                    row = methods["document_extent"][key]
                    choices, reason = select(
                        "formula", baseline[key], reviewed[key], row["observation"], margin
                    )
                    if choices["document_extent"] != row["pred"] or reason != row["reason"]:
                        raise ValueError("Document extent replay failed")
                    systems.update({k: choices[k] for k in ("document_extent", "grid_medoid")})
                normalized = {
                    k: (gt, cdm.normalize(text, strip_tags, prediction=True))
                    for k, text in systems.items()
                }
                normalized["reference_self"] = (gt, gt)
                buckets[dataset].append((item["group_id"], normalized))
            if not buckets:
                raise ValueError(f"No eligible document formulas in {suite}")
            for dataset, pairs in buckets.items():
                yield (suite, model, dataset), pairs


def runtime_id(args, runtime):
    summary = dict(
        runtime,
        version=cdm.REVISIONS["v16"],
        source=digest(args.lock),
        metric=digest(cdm.__file__),
        packages={p: version(p) for p in ("numpy", "pylatexenc", "scipy", "pillow", "Levenshtein")},
    )
    for name, arg in (("magick", "-version"), ("gs", "--version")):
        summary[name] = subprocess.check_output([name, arg], text=True).splitlines()[0]
    if args.font:
        summary["font_sha256"] = digest(args.font)
    return summary


def run(args):
    # The upstream renderer builds shell commands from the temporary directory name.
    # Use only a fixed set of relative characters with no user input from the samples.
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+(/[a-zA-Z0-9_.-]+)*", str(args.work)) or (
        ".." in args.work.parts or args.work == Path(".")
    ):
        raise ValueError("Use a simple relative work directory")
    cdm.init_renderer()
    strip_tags, render, runtime = cdm.load_cdm(args.root, args.lock, args.upstream)
    profile = runtime_id(args, runtime)
    fingerprint = sha256(json.dumps(profile, sort_keys=True).encode()).hexdigest()
    tmp = args.work / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    cache = args.work / "pairs" / fingerprint
    evaluate = partial(cdm.evaluate, render=render, tmp=tmp)
    if evaluate(("x+y=2", "x+y=2"))["f1"] != 1 or evaluate(("x+y=2", "x-y=2"))["f1"] != 0.8:
        raise RuntimeError("Missing or inconsistent rendering dependencies")
    inputs = {}
    batches = dict(predictions(args, inputs, strip_tags))
    pairs = sorted({p for rows in batches.values() for _, r in rows for p in r.values()})
    keys = {p: sha256(json.dumps(p).encode()).hexdigest() for p in pairs}
    values = {}
    missing = []
    for pair, code in keys.items():
        entry = cache / (code + ".json")
        if entry.exists() and not args.refresh:
            value = read(entry)
            if value["pair"] != code or value["profile"] != fingerprint:
                raise ValueError("Inconsistent render cache")
            values[pair] = value["metrics"]
        else:
            missing.append(pair)
    print(f"Scoring {len(missing)} of {len(pairs)} unique formula pairs", flush=True)
    if missing:
        import multiprocessing as mp

        with mp.get_context("fork").Pool(args.workers) as pool:
            for i, (p, score) in enumerate(zip(missing, pool.imap(evaluate, missing), strict=True)):
                code = keys[p]
                save(cache / (code + ".json"), dict(pair=code, profile=fingerprint, metrics=score))
                values[p] = score
                if i % 25 == 0:
                    print(i + 1, "of", len(missing), flush=True)
    reports = []
    for (suite, model, dataset), cases in batches.items():
        groups = [g for g, _ in cases]
        records = {name: [values[row[name]] for _, row in cases] for name in cases[0][1]}
        for result in cdm.summarize(dataset, groups, records):
            reports.append(dict(cohort=suite, model=model, **result))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf8") as out:
        writer = csv.DictWriter(out, fieldnames=list(reports[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(reports)
    save(
        args.output.with_suffix(".inputs.json"),
        dict(
            inputs=inputs,
            renderer=profile,
            fingerprint=fingerprint,
            pairs={keys[p]: values[p] for p in pairs},
            bootstrap=dict(seed=20261226, draws=10000, unit="group_id"),
            output_sha256=digest(args.output),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", required=True, type=Path)
    parser.add_argument("--suites", nargs="+", required=True)
    parser.add_argument("--models", nargs="+", default=["paddle18", "paddle16", "ovis"])
    parser.add_argument("--bench", type=Path, default=Path("data/benchmarks"))
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--lock", type=Path, default=Path("configs/datasets/omni_cdm.lock.json"))
    parser.add_argument("--work", type=Path, default=Path("runs/evidence/cdm"))
    parser.add_argument("--font", type=Path)
    parser.add_argument("--extent", action="store_true")
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Paired decisions against the three prior published policies on the same 375 requests."""

from argparse import ArgumentParser, Namespace
from collections import defaultdict
from pathlib import Path

import audit_repair_mini as repair
import compare_checked_history as prior
from run_hncd_config import load_config
from ocr_mech.config import digest, read, save
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs
from ocr_mech.report.checked_table import close, index
from ocr_mech.report.evidence_tables import MODELS, read_csv, write_table


def lookup(r):
    return r["model"], r["dataset"], r["task"]


def run(args):
    cfg = load_config(args.config)
    root = args.root
    previous = root/"checked-history.csv"
    meta = previous.with_suffix(".inputs.json")
    if read(meta)["revisions"] != REVISIONS or read(meta)["output"] != digest(previous):
        raise ValueError("Recompute the paired historical references first")
    target = root/"repair-lock"/"combined.csv"
    sources = [args.config, __file__, prior.__file__, repair.__file__, prior.frozen.__file__,
               target, previous, meta]
    files = {str(f): digest(f) for f in sources}
    end = index(read_csv([target]), lookup)
    before = index(read_csv([previous]), lambda r: (r["reference"], *lookup(r)))
    paths = Namespace(matrix=root/"legacy", lines=root/"history", bench=Path(cfg["bench_root"]))
    rows, cases = prior.bench.roster(paths.bench, files, "lock")
    groups = prior.batches(rows, cases, set())
    upstream = upstream_pairs(args.upstream_root)
    predictions = repair.load_outputs(root, "lock", cases, MODELS, files)
    scores = defaultdict(list)
    for model in MODELS:
        refs, raw = prior.historical(paths, model, rows, cases, files)
        responses = {k: r["combined"]["pred"] for k, r in predictions[model].items()}
        if raw != {k: r["single"]["source"] for k, r in predictions[model].items()}:
            raise ValueError("Earlier and current greedy transcripts differ")
        for policy, old in refs.items():
            choices = prior.matched(groups, old)
            data = {k: dict(original=v, spaced=v, pred=responses[k], pp6=0) for k, v in old.items()}
            for r in prior.bench.summarize(choices, data, model, upstream):
                a = before.pop((policy, *lookup(r)))
                b = end[lookup(r)]
                if (not close(r["score"], b["score"]) or not close(r["baseline"], a["reference_score"])
                        or any(a[k] != b[k] or b[k] != str(r[k]) for k in ("n", "metric", "groups"))):
                    raise ValueError("Inconsistent reference comparison")
                out = {k: v for k, v in r.items() if k not in ("pp6_forwards", "spaced", "method")
                       and not k.startswith("vs_spaced_")}
                out["reference_method"] = a["reference_method"]
                out["reference_score"] = out.pop("baseline")
                scores[policy].append(out)
        print(model, len(responses), "matches", flush=True)
    if before or len(end) != 30:
        raise ValueError("Unexpected task coverage")
    print(write_table(list(prior.adjust(scores)), args.output), args.output)
    save(args.output.with_suffix(".inputs.json"), dict(inputs=files, output=digest(args.output),
                                                      families=prior.FAMILIES, revisions=REVISIONS))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--upstream-root", type=Path, default=Path("runs/tri_audit/dataset_scores"))
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/repair-priors.csv"))
    run(cli.parse_args())

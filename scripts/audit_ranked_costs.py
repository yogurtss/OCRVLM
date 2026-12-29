#!/usr/bin/env python3
"""Reconcile the word-check budgets per distinct paragraph and count whole-word gains."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import probe_ranked_words as probe
import read_ranked as rank
from run_hncd_config import load_config
from score_distributed import manifests
from ocr_mech.config import digest, read, save
from ocr_mech.metrics.behavior import distance
from ocr_mech.metrics.target_spelling import count
from ocr_mech.report.evidence_tables import MODELS, write_table


def summarize(data, labels):
    if data.keys() != labels.keys():
        raise ValueError("Unmatched raw results")
    totals = {k: Counter() for k in rank.METHODS}
    for stamp, r in labels.items():
        entry = data[stamp]
        base = entry["texts"][rank.policy.PARENT]
        if len({entry["selected"][k] for k in rank.RANKS[:3]}) != 1:
            raise ValueError("Same-cost controls used different numbers of words")
        for k, cost in totals.items():
            v = entry["texts"][k]
            calls = entry["strips"] + 3 * entry["selected"][k]
            if calls != entry["auxiliary_calls"][k]:
                raise ValueError("Inconsistent PP6 budget")
            if k == rank.PRIMARY and base != v and not entry["verified"][k]:
                raise ValueError("Missing image-only consistency check")
            cost.update(n=1, words=entry["words"], strips=entry["strips"])
            cost.update({s: entry[s][k] for s in ("selected", "auxiliary_calls", "checks", "verified")})
            if r["source"] == "chaos_bench_block":
                edits = [e for e in entry["edits"][k] if "support" in e]
                tallies = count(r["spans"], base, v, edits)
                if tallies["nonlocal_output"]:
                    raise ValueError("Unexplained change to a target block")
                cost.update(targets=1, target_changed=int(base != v))
                cost.update({s: tallies[s] for s in
                             ("distinct", "whole", "gained", "lost", "position", "iou_half", "outside")})
            else:
                delta = distance(r["gt"], base) - distance(r["gt"], v) if base != v else 0
                cost.update(ordinary=1, ordinary_changed=int(base != v), better=int(delta > 0),
                            worse=int(delta < 0), saved=delta)
    return [dict(method=k, **c) for k, c in totals.items()]


def main(args):
    parent = args.root / "ranked-v2"
    receipt = read(parent / "inputs.json")
    if receipt["driver"] != digest(probe.__file__):
        raise ValueError("Changed reader")
    inputs = {str(p): digest(p) for p in (args.config, parent/"inputs.json", __file__)}

    def verify(p):
        inputs[str(p)] = digest(p)
        if inputs[str(p)] != receipt["inputs"][str(p)]:
            raise ValueError(f"Unverified file {p}")
        return p

    plan = read(verify(parent / "plan.json"))
    bench = Path(load_config(args.config)["bench_root"])
    labels = {}
    for group, mapping in plan["panels"].items():
        for row in manifests(args.root, bench, group, verify):
            stamp = mapping[row["sample_id"]]
            if digest(bench / row["image"]) != stamp:
                raise ValueError("Changed image")
            other = labels.setdefault(stamp, row)
            if any(row.get(k) != other.get(k) for k in ("source", "gt", "spans")):
                raise ValueError("Conflicting references")
    if len(labels) != 876 or sum(r["source"] == "chaos_bench_block" for r in labels.values()) != 311:
        raise ValueError("Expected all distinct paragraphs")
    out = []
    for model in MODELS:
        data = read(verify(parent/model/"blocks.json"))
        out.extend(dict(model=model, **v) for v in summarize(data, labels))
    print(write_table(out, args.output), args.output)
    save(args.output.with_suffix(".inputs.json"), dict(inputs=inputs, output=digest(args.output)))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/ranked-costs.csv"))
    main(cli.parse_args())

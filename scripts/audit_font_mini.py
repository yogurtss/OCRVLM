#!/usr/bin/env python3
"""Compare all native mini scores after a change in the word-level veto rule."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import audit_final_mini as mini
import audit_font_check as checks
from ocr_mech.config import digest, read, save
from ocr_mech.report.evidence_tables import MODELS


ARMS = {"original": "single", "checked": "checked"}


def build(args):
    current = checks.Study(args)
    current.old = args.root/"final-audit"
    checks.prior.pinned(current.old, "mini.inputs.json", current.inputs)
    if read(current.old/"mini.inputs.json")["stamp"] != current.previous:
        raise ValueError("Comparisons use different initial checks")
    current.args.stage = "mini"
    for p in (__file__, checks.__file__, mini.__file__):
        mini.share(current.inputs, {p: digest(p)})
    return current


def collect(run, split, cases, model, counts):
    stored = read(run.verified(run.old/split/(model+".json")))
    tok = checks.tokenizers(run.cfg, model)
    table = {}
    if stored.keys() != {c.key for c in cases}:
        raise ValueError("Unexpected case list")
    log = defaultdict(Counter)
    for c in cases:
        base = stored[c.key]
        text = base["texts"]
        inputs = dict(baseline=text["baseline"], checked=text["checked"])
        review = {}
        for start, suffix in ARMS.items():
            before = text["support_"+suffix]
            after = before
            if c.kind == "paragraph":
                record = base["review"][start]
                if (record["results"]["support"] != before or
                        record["results"]["source"] != inputs["baseline" if suffix == "single" else "checked"]):
                    raise ValueError("Wrong parent transcript")
                outcome = run.assess(run.verified(c.path), record, *tok)
                review[start] = outcome
                after = outcome["results"][checks.MAIN]
            elif before != inputs["baseline" if suffix == "single" else "checked"]:
                raise ValueError("Non-paragraph changed")
            label = checks.MAIN+"_"+suffix
            inputs[label] = after
            log[label, c.kind].update(n=1, changed=before != after,
                                      removed=len(checks.prior.rules.edits(before, after)))
        table[c.key] = dict(texts=inputs, review=review, decisions={}, pp6=base["pp6"])
    for (method, scope), values in sorted(log.items()):
        counts.append(dict(split=split, model=model, method=method, scope=scope, **values))
    path = run.args.output/split/(model+".json")
    save(path, table)
    run.inputs[str(path)] = digest(path)
    return table


def run_all(args):
    run = build(args)
    scoring = mini.repair
    tables = defaultdict(list)
    upstream = mini.omni_upstream.upstream_pairs(args.upstream_root)
    for split in mini.bench.SPLITS:
        _, rows, cases, shared = mini.reference(run, split)
        batches = {"scores": scoring.audit.batches(rows, cases, set()),
                   "distinct": scoring.audit.batches(rows, cases, shared)}
        effects = defaultdict(list)
        for m in MODELS:
            data = collect(run, split, cases, m, tables["mini"])
            for suffix in ARMS.values():
                method = checks.MAIN+"_"+suffix
                batch = mini.readings(data, method)
                mode = "single" if suffix == "single" else "combined"
                for name, groups in batches.items():
                    for r in scoring.score(groups, batch, m, upstream, mode):
                        if r["scope"] == "paragraph":
                            r["method"] = method
                        effects[name, method].append(dict(split=split, variant=method, **r))
            print(split, m, len(data), "requests", flush=True)
        for (name, _), values in effects.items():
            tables[name].extend(checks.adjusted(values, 30))
    run.publish(tables)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--references", type=Path, nargs=4, required=True)
    cli.add_argument("--upstream-root", type=Path, default=Path("runs/tri_audit/dataset_scores"))
    cli.add_argument("--root", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/font-check"))
    cli.add_argument("--cached", action="store_true")
    cli.set_defaults(stage="history")
    run_all(cli.parse_args())

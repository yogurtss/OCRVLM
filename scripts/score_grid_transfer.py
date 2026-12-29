#!/usr/bin/env python3
"""Check direct reads after removing earlier and same-wave phrase reuse."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from evidence_ctc import load_control
from run_hncd_config import load_config
from score_dataset_metrics import matrix_data
from score_evidence import limit_union
from score_line_reuse import waves
from verify_grid_replay import DIRECT, check_protocol
from ocr_mech.config import digest, read, save
from ocr_mech.data.single_reader import content, grams
from ocr_mech.metrics.dataset_scores import matrix_pair
from ocr_mech.metrics.evidence import measure
from ocr_mech.metrics.line_reuse import subsets
from ocr_mech.report.evidence_tables import MODELS, write_table


def unique_items(rows):
    """Drop all sides of a match, including matches to a different suite in this wave."""
    sets = {}
    for r in rows:
        key = r["sample_id"]
        if key in sets:
            raise ValueError("Repeated sample ID in transfer wave")
        sets[key] = {(r["source"], text) for text in grams(content(r["gt"]))}
    counts = Counter(term for terms in sets.values() for term in terms)
    return {k for k, v in sets.items() if v and all(counts[t] == 1 for t in v)}


def parts(rows, details, unique, caps):
    base = dict(subsets(rows, details))["reduced"]
    for name, initial in [("reduced", base),
                          ("unique", [r for r in base if r["sample_id"] in unique])]:
        if not initial:
            raise ValueError("No eligible text")
        yield name, initial
        kept = [r for r in initial if r["sample_id"] not in caps]
        if not kept:
            raise ValueError("No uncapped comparison")
        yield name + "_uncapped", kept


def score(args, cfg, inputs):
    parent = args.root / "transfer"
    fresh = args.root / "transfer-fresh"
    groups = [(s, r, d) for w, s, r, d in waves(args, inputs) if w == "transfer"]
    unique = unique_items(r for _, rows, _ in groups for r in rows)
    for suite, rows, details in groups:
        expected = digest(args.bench / "evidence_lines" / (suite + ".jsonl"))
        pp6 = load_control(parent / suite, inputs)
        if not pp6 or set(pp6) != {r["sample_id"] for r in rows}:
            raise ValueError("Need all PP6 predictions")
        caps = limit_union(fresh, MODELS, [suite], inputs)
        groups_to_score = list(parts(rows, details, unique, caps))
        for model in MODELS:
            old, new = (read(p / suite / model / "run.json") for p in (parent, fresh))
            check_protocol(cfg, model, old, new, expected)
            if old["methods"]["cover_lines"] != (cfg["methods"] | cfg["optional_methods"])["cover_lines"]:
                raise ValueError("Changed previous method")
            r1, before = matrix_data(parent, model, [suite], args.bench, inputs)
            r2, after = matrix_data(fresh, model, [suite], args.bench, inputs)
            if rows != r1 or rows != r2:
                raise ValueError("Mismatched evaluation wave")
            pool = {m: after[m] for m in DIRECT}
            pool.update(cover_lines=before["cover_lines"], ctc_only=pp6)
            pairs = [("baseline", k, k != "baseline") for k in pool]
            pairs.extend((k, "grid_fields", True) for k in ("cover_lines", "ctc_only", "grid_line"))
            for name, group in groups_to_score:
                for result in measure(group, pool, matrix_pair, pairs):
                    yield dict(suite=suite, model=model, sample=name, **result)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--root", type=Path, default=Path("runs/evidence"))
    p.add_argument("--validation", type=Path, required=True)
    p.add_argument("--test", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    cfg = load_config(args.config)
    args.bench = Path(cfg["bench_root"])
    args.through = "transfer"
    inputs = {str(f): digest(f) for f in (__file__, args.config)}
    print(write_table(score(args, cfg, inputs), args.output), "direct transfer comparisons")
    save(args.output.with_suffix(".inputs.json"), dict(inputs=inputs, output=digest(args.output)))

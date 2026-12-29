#!/usr/bin/env python3
"""Separate case-only changes from lexical and punctuation edits in the saved word reads."""

from argparse import ArgumentParser
import csv
from pathlib import Path
from string import ascii_lowercase, ascii_uppercase

from probe_word_agreement import SUITES, policy, roster
from run_hncd_config import load_config
from ocr_mech.config import digest, read, save
from ocr_mech.metrics.dataset_scores import paired_ci
from ocr_mech.report.evidence_tables import MODELS, write_table

LOWER = str.maketrans(ascii_uppercase, ascii_lowercase)


def audit(rows, outputs, ref, method):
    if not rows or {r["sample_id"] for r in rows} != outputs.keys() or len(rows) != len(outputs):
        raise ValueError("Missing or repeated words")
    before, after = [], []
    changes = gained = lost = exact = case_changed = case_gain = case_loss = 0
    for row in rows:
        pred = outputs[row["sample_id"]]
        gt, a, b = row["gt"], pred[ref], pred[method]
        changes += a != b
        exact += gt == b
        gained += a != gt == b
        lost += a == gt != b
        same = a != b and a.translate(LOWER) == b.translate(LOWER)
        case_changed += same
        case_gain += same and b == gt
        case_loss += same and a == gt
        for bucket, text in [(before, a), (after, b)]:
            good = int(text.translate(LOWER) == gt.translate(LOWER))
            bucket.append((row["group_id"], good, 1))
    low, high = paired_ci(before, after)
    delta = [b[1] - a[1] for a, b in zip(before, after, strict=True)]
    return dict(
        n=len(rows), groups=len({r["group_id"] for r in rows}), changes=changes, exact=exact,
        rescued=gained, harmed=lost, case_changed=case_changed, case_rescued=case_gain,
        case_harmed=case_loss, folded_before=sum(t[1] for t in before),
        folded_after=sum(t[1] for t in after), folded_rescued=delta.count(1),
        folded_harmed=delta.count(-1), folded_delta=sum(delta) / len(rows), low=low, high=high,
    )


def run(args, inputs):
    prior = args.root / "effects.csv"
    meta = prior.with_suffix(".inputs.json")
    stamp = read(meta)
    inputs[str(prior)], inputs[str(meta)] = digest(prior), digest(meta)
    if inputs[str(prior)] != stamp["output"] or digest(args.config) != stamp["inputs"][str(args.config)]:
        raise ValueError("Different word comparison")
    with prior.open() as fh:
        scores = list(csv.DictReader(fh))
    bench = Path(load_config(args.config)["bench_root"])
    seen, checked = set(), set()
    for suite in (*SUITES, "extra_form"):
        rows = roster(bench, suite)
        for model in MODELS:
            table = {}
            for row in rows:
                key = row["sample_id"]
                path = args.root / suite / model / (key + ".json")
                data = read(path)
                p = data["protocol"]
                for source, checksum in p["code"].items():
                    if source not in checked:
                        inputs[source] = digest(source)
                        checked.add(source)
                    if inputs[source] != checksum:
                        raise ValueError("Stale word decisions")
                if (p["sample"] != key or p["pixels"] != row["pixel_sha256"]
                        or digest(path) != stamp["inputs"][str(path)]
                        or p["code"][str(policy.__file__)] != digest(policy.__file__)):
                    raise ValueError("Word history does not match the recorded run")
                table[key] = policy.decisions(**data["item"])
            if len(table) != len(rows):
                raise ValueError("Duplicated word")
            for s in scores:
                if (s["suite"], s["model"]) != (suite, model):
                    continue
                kind = s["kind"]
                group = [r for r in rows if kind in ("all", r["kind"])]
                chosen = {r["sample_id"]: table[r["sample_id"]] for r in group}
                keys = {k: s[k] for k in ("suite", "kind", "model", "reference", "method")}
                outcome = audit(group, chosen, s["reference"], s["method"])
                for k in ("n", "groups", "changes", "exact", "rescued", "harmed"):
                    if outcome[k] != int(s[k]):
                        raise ValueError("Strict scores do not reproduce")
                seen.add(tuple(keys.values()))
                yield dict(**keys, **outcome)
    if len(seen) != len(scores) or len(scores) != 13 * len(MODELS) * 14:
        raise ValueError("Missing expected word comparisons")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    args = p.parse_args()
    if args.output.resolve() == (args.root / "effects.csv").resolve():
        p.error("Choose a separate file for the audit")
    inputs = {str(f): digest(f) for f in (__file__, args.config, policy.__file__)}
    results = list(run(args, inputs))
    print(write_table(results, args.output), "case comparisons")
    save(args.output.with_suffix(".inputs.json"), dict(inputs=inputs, output=digest(args.output)))

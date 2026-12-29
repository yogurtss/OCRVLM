#!/usr/bin/env python3
"""Cross-tabulate the four decoded corners of a two-group visual feature replacement."""

from argparse import ArgumentParser
from collections import Counter
import csv
from pathlib import Path

from line_study import SUITES
from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.metrics.dataset_scores import DATASETS, line_counts
from ocr_mech.report.evidence_tables import MODELS, write_table


CORNERS = dict(original="original_replay", local="local_line",
               context="context_line", masked="masked_replay")


def counts(items):
    """Items contain a four-way edit tuple, a cap indicator tuple and the reference size."""
    stats = Counter()
    for (a, local, other, full), capped, chars in items:
        if len(capped) != 4 or min(a, local, other, full) < 0 or chars < 1:
            raise ValueError("Incomplete or invalid four-way comparison")
        stats.update(
            n=1, chars=chars, rescued=int(a > 0 and full == 0), harmed=int(a == 0 and full > 0),
            only_local=int(a > 0 and full == local == 0 and other > 0),
            only_context=int(a > 0 and full == other == 0 and local > 0),
            either=int(a > 0 and full == local == other == 0),
            neither=int(a > 0 and full == 0 and local > 0 and other > 0),
            context_alone=a - other, context_after_local=local - full,
            interaction=local + other - a - full,
            positive=int(local + other > a + full), negative=int(local + other < a + full),
            zero=int(local + other == a + full), capped=int(any(capped)),
            new_cap=int(not capped[0] and any(capped[1:])),
        )
        for name, e, hit in zip(CORNERS, (a, local, other, full), capped, strict=True):
            stats[name + "_edits"] += e
            stats[name + "_caps"] += hit
            stats[name + "_cap_edits"] += e * hit
    if not stats:
        raise ValueError("Empty source subset")
    return dict(stats)


def summarize(observations):
    if set(observations) != set(MODELS):
        raise ValueError("Expected all three readers")
    keys = set(observations[MODELS[0]])
    if not keys or any(keys != set(o) for o in observations.values()):
        raise ValueError("Masks differ between readers")
    if any(len({m[k][2] for m in observations.values()}) != 1 for k in keys):
        raise ValueError("Mismatched target sizes")
    common = {k for k in keys if not any(any(m[k][1]) for m in observations.values())}
    for model in MODELS:
        for sample, selected in [("all", keys), ("uncapped", common)]:
            if selected:
                stats = counts(observations[model][k] for k in sorted(selected))
                yield dict(model=model, sample=sample, excluded=len(keys - selected), **stats)


def compare_totals(row, scores):
    """Require the unfiltered counts to match each prior direct replay."""
    ref = {t["method"]: t for t in scores if t["model"] == row["model"]}
    for name, method in CORNERS.items():
        t = ref[method]
        if (row["n"], row["chars"], row[name + "_edits"]) != tuple(
                int(t[f]) for f in ("n", "chars", "edits")):
            raise ValueError(f"Disagrees with {method}")
    if int(ref["original_replay"]["original_drift"]) == 0:
        for field in ("rescued", "harmed"):
            if int(ref["masked_replay"][field]) != row[field]:
                raise ValueError(f"Different {field} count")


def audit(root, probe, inputs):
    csv_file = probe / "scores.csv"
    note = csv_file.with_suffix(".inputs.json")
    receipt = read(note)
    inputs.update({str(p): digest(p) for p in (note, csv_file)})
    if receipt["output"] != inputs[str(csv_file)]:
        raise ValueError("The parent summary changed")

    def check(path):
        inputs[str(path)] = digest(path)
        if receipt["inputs"].get(str(path)) != inputs[str(path)]:
            raise ValueError(f"Changed input {path}")

    with csv_file.open(newline="", encoding="utf8") as f:
        scores = list(csv.DictReader(f))
    for group in dict.fromkeys(r["group"] for r in scores):
        folder, suites = SUITES[group]
        for suite in suites:
            manifest = root / folder / suite / "manifest.jsonl"
            check(manifest)
            cases = read_rows(manifest)
            dataset = DATASETS[cases[0]["source"]]
            base = [r for r in scores if r["group"] == group and r["dataset"] == dataset
                    and r["reference"] == "baseline"]
            total = [r for r in base if r["method"] == "baseline" and r["subset"] == "all"]
            if (len(total) != len(MODELS) or {r["model"] for r in total} != set(MODELS)
                    or any(int(r["n"]) != len(cases) or r["pilot_limit"] for r in total)
                    or len({r["masks"] for r in total}) != 1):
                raise ValueError("Missing complete parent summaries")
            if not int(total[0]["masks"]):
                continue
            observations = {}
            for model in MODELS:
                info = observations[model] = {}
                for case in cases:
                    k = case["sample_id"]
                    path = probe / suite / model / (k + ".json")
                    if str(path) not in receipt["inputs"]:
                        continue
                    check(path)
                    item = read(path)
                    spec = item["protocol"]
                    if (spec["suite"], spec["id"]) != (suite, k) or not spec["policy"]["masked_input"]:
                        raise ValueError("Wrong masked input")
                    reads = item["result"]["reads"]
                    edits = tuple(line_counts(case["gt"], reads[f]["pred"])[2] for f in CORNERS)
                    caps = tuple(reads[f]["truncated"] for f in CORNERS)
                    info[k] = edits, caps, len(case["gt"])
                if len(info) != int(total[0]["masks"]):
                    raise ValueError("Incomplete observations")
            for row in summarize(observations):
                if row["sample"] == "all":
                    compare_totals(row, [r for r in base if r["subset"] == "masked"])
                yield dict(group=group, dataset=dataset, suite=suite, **row)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--probes", nargs="+", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    inputs = {__file__: digest(__file__)}
    rows = [r for probe in args.probes for r in audit(args.root, probe, inputs)]
    if len({(r["suite"], r["sample"], r["model"]) for r in rows}) != len(rows):
        cli.error("Duplicate suites")
    print(write_table(rows, args.output), "summary rows")
    save(args.output.with_suffix(".inputs.json"), dict(inputs=inputs, output=digest(args.output)))

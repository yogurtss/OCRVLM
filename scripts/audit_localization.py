#!/usr/bin/env python3
"""Measure proposal, coordinate and final-reading drift on the same archived Paddle 1.8 lines."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import math
from pathlib import Path

from audit_local_agreement import SUITES, proposal
from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.interventions import local_agreement, nearby_ink
from ocr_mech.metrics.dataset_scores import DATASETS, line_counts
from ocr_mech.report.evidence_tables import write_table


def compare(row, record):
    base = row["base"]
    raw = record["result"]
    spec = record["protocol"]
    if (spec["base"], spec["id"], spec["suite"]) != (base, row["sample_id"], row["suite"]):
        raise ValueError("Different baseline, ID or source suite")
    archived = {p["pred"]: p for p in row["cands"]}
    new = {p["pred"]: p for p in raw["proposals"]}
    if len(archived) != row["n_cands"] or len(new) != len(raw["proposals"]):
        raise ValueError("Repeated or missing candidate")
    old_pred = local_agreement.choices(base, [proposal(c) for c in row["cands"]])
    new_pred = nearby_ink.select(base, raw, legacy=True)
    shared = new.keys() & archived.keys()
    counts = Counter(
        n=1, earlier=len(archived), latest=len(new), shared=len(shared),
        changed_pool=int(archived.keys() != new.keys()),
        changed_order=int(tuple(archived) != tuple(new)),
        different_span=0, different_step=0, moved_fixed=0, fixed_fallback=0,
        moved_cursor=0, unavailable=0,
    )
    for k in shared:
        a, b = archived[k], new[k]
        counts["different_span"] += int(tuple(a["span"]) != tuple(b["span"]))
        counts["different_step"] += int(a["step"] != b["step"])
        points = b["locations"]
        counts["fixed_fallback"] += int(points["fixed"].get("fallback", False))
        for name in ("cursor", "fixed"):
            counts["moved_" + name] += int(not math.isclose(
                a["cx"], points[name]["x"], abs_tol=1e-6
            ))
        counts["unavailable"] += int("skipped" in b)
    for rule in ("strict", "no_render"):
        a, b = old_pred[rule], new_pred["fixed_" + rule]
        counts[rule + "_different"] = int(a != b)
        counts[rule + "_different_same_pool"] = int(a != b and archived.keys() == new.keys())
        for side, chosen in [("earlier", a), ("latest", b)]:
            counts[rule + "_" + side + "_edits"] = line_counts(row["gt"], chosen)[2]
    return counts


def evaluate(args, inputs):
    roots = {"vis_dev": args.old, "dev726": args.dev, "fresh375": args.dev}
    for name, suites in SUITES.items():
        path = args.archive / ("dual_ab_" + name + ".jsonl")
        inputs[str(path)] = digest(path)
        root = roots[name]
        meta = root / "scores.inputs.json"
        inputs[str(meta)] = digest(meta)
        manifest = read(meta)
        if manifest["output"] != digest(root / "scores.csv"):
            raise ValueError("Stale score archive")
        expected = set()
        for suite in suites:
            folder = root / suite / "paddle18"
            expected.update(str(p) for p in folder.glob("*.json"))
        groups = defaultdict(Counter)
        for row in read_rows(path):
            if row["suite"] not in suites or Path(row["sample_id"]).name != row["sample_id"]:
                raise ValueError("Unexpected source")
            file = root / row["suite"] / "paddle18" / (row["sample_id"] + ".json")
            key = str(file)
            if key not in expected or manifest["inputs"].get(key) != digest(file):
                raise ValueError(f"Stale, missing or repeated observation {file}")
            expected.remove(key)
            groups[row["source"]].update(compare(row, read(file)))
        if expected:
            raise ValueError("Unmatched latest predictions")
        for source, counts in groups.items():
            yield dict(group=name, dataset=DATASETS[source], model="paddle18", **counts)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for field in ("archive", "dev", "old", "output"):
        cli.add_argument("--" + field, type=Path, required=True)
    args = cli.parse_args()
    files = {str(p): digest(p) for p in (
        __file__, local_agreement.__file__, nearby_ink.__file__,
        Path(__file__).with_name("audit_local_agreement.py"),
    )}
    print(write_table(evaluate(args, files), args.output), "comparisons")
    save(args.output.with_suffix(".inputs.json"), dict(inputs=files, output=digest(args.output)))

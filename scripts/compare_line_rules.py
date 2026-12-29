#!/usr/bin/env python3
"""Audit a fixed proposal pool on disjoint line suites. Report paired increments."""

import argparse
import csv
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from score_lines import controls, matched, probe_controls
from score_public_mini import control, paired

from ocr_mech.config import digest, read
from ocr_mech.data.server import read_rows
from ocr_mech.interventions.line_evidence import select
from ocr_mech.metrics.faithful import contrast, reading, transitions
from ocr_mech.metrics.public_mini import summarize

RECORDED = (
    "baseline",
    "line_evidence",
    "boundary_sum",
    "regional",
    "regional_lite",
    "regional_units",
    "right_context",
    "regional_right",
)


def first_vs_span(folder, records, base, rule):
    """Same CTC weight, query batches and candidate set, changing only the horizon."""
    probes = read(folder / "candidate_probe.json")["rows"]
    table = {(p["sample_id"], p["candidate"]): p for p in probes}
    names = ("step_raw", "step_joint", "span_joint", "step_sum", "span_sum")
    out = {n: {} for n in names}
    for k, item in records.items():
        best = {n: (rule["margin"], base[k]["pred"]) for n in names}
        for e in item["edits"]:
            probe = table[k, e["pred"]]
            if "skip" in probe:
                continue
            first, full = probe["first"]["intact"], probe["full"]["intact"]
            c = min(e["ctc"])
            clip = min(rule["clip"], c)
            for n, score in zip(
                names, (first, first + clip, full + clip, first + c, full + c), strict=True
            ):
                if score > best[n][0]:
                    best[n] = (score, e["pred"])
        for n, (_, prediction) in best.items():
            out[n][k] = dict(item, pred=prediction)
    return out


def additional_controls(rows, base, units, margin):
    # Hold the winner fixed. The precheck b+2c>margin is an upper bound even
    # for "double": absent local scores cannot make a skipped proposal pass.
    out = {"twice_local": {}, "twice_ctc": {}}
    for row in rows:
        key = row["sample_id"]
        item = units[key]
        winner = select(item["edits"], 5, -math.inf, "unbounded")
        local = item.get("unit", {}).get("visual")
        scores = {"twice_local": local, "twice_ctc": min(winner["ctc"]) if winner else None}
        for label, v in scores.items():
            use = winner and v is not None and v > 0 and winner["lm"] + 2 * v > margin
            out[label][key] = dict(item, pred=(winner if use else base[key])["pred"])
    return out


def proposals(rows, base, units):
    out = Counter()
    for row in rows:
        k = row["sample_id"]
        item = units[k]
        out["read"] += item["line_read"] is not None
        out["lines_with_edits"] += bool(item["edits"])
        out["edits"] += len(item["edits"])
        out["localized"] += "unit" in item
        out["reviewed"] += item.get("unit", {}).get("review", False)
        for span in row["spans"]:
            pair = contrast(row, span)
            original = reading(pair, base[k]["pred"])
            if original != "corrected":
                continue
            out["corrected"] += 1
            out["proposed_source"] += any(
                reading(pair, e["pred"]) == "source" for e in item["edits"]
            )
    return out


def load_pool(matrix, model, suites):
    groups = set()
    rows = []
    data = {n: {} for n in RECORDED}
    params = None
    probed = None
    for name in suites:
        folder = matrix / name / model
        run = read(folder / "run.json")
        manifest = folder.parent / "manifest.jsonl"
        if digest(manifest) != run["manifest_sha256"]:
            raise ValueError("Inconsistent manifest")
        batch = read_rows(manifest)
        g = {r["group_id"] for r in batch}
        if g & groups or any(r["sample_id"] in data["baseline"] for r in batch):
            raise ValueError("Overlapping pools")
        groups.update(g)
        rows.extend(batch)
        methods = {k: run["methods"][k] for k in RECORDED}
        spec = (run["model"], run["runtime"], methods)
        if params is not None and params != spec:
            raise ValueError("Mixed models or inference settings")
        params = spec
        current = {n: paired(folder / (n + ".jsonl"), batch) for n in RECORDED}
        for n, records in current.items():
            data[n].update(records)
        for key, u in current["regional_units"].items():
            for n in ("line_evidence", "regional", "regional_lite"):
                a = current[n][key]
                if a["edits"] != u["edits"] or a["line_read"] != u["line_read"]:
                    raise ValueError(f"Proposal mismatch for {key} ({n})")
        if (folder / "candidate_probe.json").exists():
            checks = probe_controls(
                folder, current["line_evidence"], current["baseline"], methods["line_evidence"]
            )
            checks.update(
                first_vs_span(
                    folder, current["line_evidence"], current["baseline"], methods["line_evidence"]
                )
            )
            if probed is None:
                probed = {n: {} for n in checks}
            for n, records in checks.items():
                probed[n].update(records)
    original = data["baseline"]
    data.update(controls(data, methods, original))
    if probed is not None and all(v.keys() == original.keys() for v in probed.values()):
        data.update(probed)
    data.update(
        additional_controls(
            rows, original, data["regional_units"], methods["regional_units"]["line"]["margin"]
        )
    )
    data["oracle"] = control(rows, original, data["line_evidence"], "oracle", 0)
    for name in ("ctc", "lm", "joint"):
        data["matched_" + name] = matched(
            rows, data["regional_units"], original, name, clip=math.inf
        )
    return rows, data


def results(rows, data):
    controls = (
        "baseline",
        "ctc_direct",
        "ctc_ctc",
        "ctc_lm",
        "ctc_unbounded",
        "stop_first",
        "stop_boundary",
        "stop_one_more",
        "boundary_sum",
        "line_evidence",
        "regional_lite",
        "regional",
        "unit_no_split",
        "unit_length",
        "twice_local",
        "twice_ctc",
        "regional_units",
        "right_context",
        "regional_right",
        "flank_right",
        "flank_end",
        "flank_no_control",
        "flank_target",
        "flank_displaced",
        "flank_wrong",
        "matched_ctc",
        "matched_lm",
        "matched_joint",
        "step_raw",
        "step_joint",
        "span_joint",
        "step_sum",
        "span_sum",
        "split_full",
        "split_first",
        "split_both",
        "cut_late",
        "cut_dual",
        "joint_dual",
        "joint_split",
        "oracle",
    )
    for label, sub in [
        ("all", rows),
        ("target", [r for r in rows if r["spans"]]),
        ("ordinary", [r for r in rows if not r["spans"]]),
    ]:
        if not sub or (label != "all" and len(sub) == len(rows)):
            continue
        pool = proposals(sub, data["baseline"], data["regional_units"])
        for ref, names in [
            ("baseline", controls),
            ("ctc_unbounded", ("unit_no_split", "regional_units", "regional")),
            ("unit_no_split", ("regional_units", "twice_local", "unit_length")),
            ("unit_length", ("regional_units",)),
            ("regional", ("regional_right",)),
            ("flank_no_control", ("right_context",)),
            ("step_joint", ("span_joint",)),
            ("step_sum", ("span_sum",)),
            ("stop_first", ("stop_boundary", "stop_one_more", "boundary_sum")),
            ("stop_boundary", ("stop_one_more", "boundary_sum")),
            ("stop_one_more", ("boundary_sum",)),
            ("regional_lite", ("regional", "regional_units")),
            ("line_evidence", ("regional", "regional_units")),
        ]:
            for method in names:
                if (
                    ref not in data
                    or method not in data
                    or (label != "all" and method.startswith("matched_"))
                ):
                    continue
                a, b = data[ref], data[method]
                report = summarize(sub, a, b)
                change = transitions(sub, a, b)
                metric = report["metrics"]["CER"]
                yield dict(
                    tier=label,
                    n=len(sub),
                    groups=report["groups"],
                    ref=ref,
                    method=method,
                    before=metric["baseline"],
                    after=metric["method"],
                    delta=metric["delta"],
                    lo=metric["ci95"][0],
                    hi=metric["ci95"][1],
                    edits=report["changes"],
                    wins=metric["wins"],
                    losses=metric["losses"],
                    correct=report["baseline_exact"],
                    rescue=report["wrong_to_correct"],
                    harm=report["correct_to_wrong"],
                    upper95=report["group_harm_upper95"],
                    **{
                        key: change.get(key)
                        for key in (
                            "aligned_source",
                            "aligned_corrected",
                            "aligned_ambiguous",
                            "prior_to_source",
                            "source_lost",
                        )
                    },
                    **{
                        "pool_" + key: pool[key]
                        for key in (
                            "read",
                            "lines_with_edits",
                            "edits",
                            "localized",
                            "reviewed",
                            "corrected",
                            "proposed_source",
                        )
                    },
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("--models", nargs="+", default=["paddle18", "paddle16"])
    parser.add_argument("--suites", nargs="+", default=["vis_check", "vis_probe"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = []
    for model in args.models:
        rows, data = load_pool(args.matrix, model, args.suites)
        out.extend(
            dict(model=model, suites="+".join(args.suites), **r) for r in results(rows, data)
        )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=out[0], lineterminator="\n")
        writer.writeheader()
        for r in out:
            writer.writerow({k: round(v, 9) if isinstance(v, float) else v for k, v in r.items()})
    print(len(out), "comparisons", args.output)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Replay the archived Paddle 1.8 proposal pool with and without rendered comparisons."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import defaultdict
from math import isclose
from pathlib import Path

from score_public_mini import paired
from ocr_mech.config import digest, save
from ocr_mech.data.server import read_rows
from ocr_mech.interventions import local_agreement as rule
from ocr_mech.metrics.behavior import distance
from ocr_mech.metrics.dataset_scores import matrix_pair
from ocr_mech.metrics.evidence import measure
from ocr_mech.report.evidence_tables import write_table


SUITES = {
    "vis_dev": ("vis_dev",),
    "dev726": ("vis_check", "vis_probe", "vis_shift", "vis_sibling", "hwdb_check", "hwdb_repeat"),
    "fresh375": ("vis_extent", "hwdb_extent", "vis_cover"),
}


def proposal(c):
    v = c["dual_ab"]
    a, b = v["d_rend_a"], v["d_rend_b"]
    checks = {
        "p_rend": (a + b) / 2, "disc_rend": (b - a) / 2,
        "blank_cal": v["d_near"] - v["d_blank"], "far_cal": v["d_near"] - v["d_far"],
        "cal_diff": v["d_near"] - (a + b) / 2,
    }
    if not all(isclose(v[k], value, rel_tol=1e-9, abs_tol=1e-9) for k, value in checks.items()):
        raise ValueError("Inconsistent archived likelihoods")
    return rule.Trial(
        c["pred"], c["step_margin"], c["full_vlm"], c["cover_vlm"],
        v["d_near"], v["d_far"], v["d_blank"], v["shift_drop"], a, b,
    )


def group_records(rows, archive, base):
    ids = {r["sample_id"] for r in rows}
    if len(ids) != len(rows) or ids != archive.keys() or ids != base.keys():
        raise ValueError("Missing, duplicated or extra IDs in local candidate archive")
    systems = {"baseline": base, **{k: {} for k in rule.METHODS}}
    for key, q in archive.items():
        if q["base"] != base[key]["pred"] or len(q["cands"]) != q["n_cands"]:
            raise ValueError(f"Different original or proposal count for {key}")
        predictions = rule.choices(q["base"], [proposal(c) for c in q["cands"]])
        for name, pred in predictions.items():
            systems[name][key] = dict(pred=pred)
    for r in rows:
        q = archive[r["sample_id"]]
        if (
            any(r[k] != q[k] for k in ("gt", "source", "group_id"))
            or distance(r["gt"], q["base"]) != q["base_edits"]
            or any(distance(r["gt"], c["pred"]) != c["edit_dist"] for c in q["cands"])
        ):
            raise ValueError("Different grouping, reference or stale evaluation")
    pairs = [("baseline", name, True) for name in systems]
    pairs += [("strict", name, True) for name in rule.METHODS if name != "strict"]
    for record in measure(rows, systems, matrix_pair, pairs):
        yield dict(proposals=sum(r["n_cands"] for r in archive.values()), **record)


def scores(args, inputs):
    for tag, suites in SUITES.items():
        path = args.archive / ("dual_ab_" + tag + ".jsonl")
        inputs[str(path)] = digest(path)
        cached = read_rows(path)
        archive = {r["sample_id"]: r for r in cached}
        if len(archive) != len(cached):
            raise ValueError("Duplicate archived IDs")
        groups = defaultdict(list)
        base = {}
        for suite in suites:
            manifest = args.matrix / suite / "manifest.jsonl"
            baseline = manifest.parent / "paddle18" / "baseline.jsonl"
            for file in (manifest, baseline):
                inputs[str(file)] = digest(file)
            rows = read_rows(manifest)
            records = paired(baseline, rows)
            for r in rows:
                key = r["sample_id"]
                if key in base or archive[key]["suite"] != suite:
                    raise ValueError("Suite mismatch")
                groups[r["source"]].append(r)
                base[key] = records[key]
        if base.keys() != archive.keys():
            raise ValueError("Unexpected archived rows")
        for rows in groups.values():
            ids = [r["sample_id"] for r in rows]
            data = {k: archive[k] for k in ids}
            for score in group_records(rows, data, {k: base[k] for k in ids}):
                yield dict(group=tag, model="paddle18", **score)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=Path("runs/single_vlm_probes"))
    p.add_argument("--matrix", type=Path, default=Path("runs/tri_audit/matrix"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    inputs = dict(driver=digest(__file__), rule=digest(rule.__file__))
    total = write_table(scores(args, inputs), args.output)
    save(args.output.with_suffix(".inputs.json"), inputs)
    print(total, "comparisons")

#!/usr/bin/env python3
"""Summarize natural paired probes without exporting any text or images."""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ocr_mech.config import digest, read
from ocr_mech.data.server import read_rows
from ocr_mech.metrics.faithful import contrast
from ocr_mech.metrics.public_mini import paired_interval


def load_reports(folder):
    report = read(folder / "annotation_probe.json")
    manifest = folder.parent / "manifest.jsonl"
    if report["manifest"] != digest(manifest):
        raise ValueError("Different manifest")
    for name, h in report["predictions"].items():
        if digest(folder / (name + ".jsonl")) != h:
            raise ValueError("Different predictions")
    data = report["rows"]
    if len(data) != sum(len(r["spans"]) for r in read_rows(manifest)):
        raise ValueError("Incomplete diagnostic")
    if any("skip" in r for r in data):
        raise ValueError("Skipped annotations need separate reporting")
    return data


def contrast_scores(row, channel):
    a = row[channel]
    if any(v is None for v in a.values()):
        return {}
    original = a["intact"]
    effects = {
        "raw": (0.0, original),
        "target_blur": (original, a["near"]),
        "far_minus_near": (a["near"], a["far"]),
    }
    if channel == "ctc":
        return effects
    controls = fmean(a["control" + str(k)] for k in range(3))
    effects.update(
        late_target=(original, a["late_target"]),
        late_remote=(original, a["late_remote"]),
        late_prefix=(original, a["late_prefix"]),
        late_control=(original, controls),
        late_specificity=(a["late_remote"], a["late_target"]),
        late_vs_controls=(controls, a["late_target"]),
        early_target=(original, a["early_target"]),
        early_remote=(original, a["early_remote"]),
        early_prefix=(original, a["early_prefix"]),
        early_specificity=(a["early_target"], a["early_remote"]),
    )
    return effects


def strata(rows):
    yield "all", rows
    for state in ("source", "corrected", "other", "ambiguous"):
        sub = [x for x in rows if x["observed"]["baseline"] == state]
        if sub:
            yield state, sub
        if state not in ("source", "corrected"):
            continue
        for suffix, group in [
            ("equal_bpe", [x for x in sub if x["prior_bpe"] == x["source_bpe"]]),
            (
                "located",
                [
                    x
                    for x in sub
                    if x["locator"] == "ctc"
                    and not x["overlap"]
                    and x["ink_ratio"]
                    and 0.8 <= x["ink_ratio"] <= 1.25
                ],
            ),
        ]:
            if group:
                yield state + "_" + suffix, group


def summary(rows):
    for label, sub in strata(rows):
        for channel in ("first", "full", "ctc"):
            vals = defaultdict(list)
            for x in sub:
                for k, (a, b) in contrast_scores(x, channel).items():
                    vals[k].append((x["group_id"], a, b))
            for metric, records in vals.items():
                groups, before, after = zip(*records, strict=True)
                delta = [b - a for a, b in zip(before, after, strict=True)]
                lo, hi = paired_interval(delta, groups)
                yield dict(
                    subset=label,
                    channel=channel,
                    contrast=metric,
                    total=len(sub),
                    n=len(delta),
                    groups=len(set(groups)),
                    base=fmean(before),
                    changed=fmean(after),
                    mean=fmean(delta),
                    lo=lo,
                    hi=hi,
                    positive=sum(d > 0 for d in delta),
                    negative=sum(d < 0 for d in delta),
                    crosses_up=sum(a < 0 < b for _, a, b in records),
                    crosses_down=sum(a > 0 > b for _, a, b in records),
                )


def boundary_summary(rows):
    """Keep scoring endpoints fixed when the two native segmentations are decomposed."""
    for group in ("all", "source", "corrected", "other", "ambiguous"):
        for direction in (
            "all",
            "longer",
            "equal",
            "shorter",
            "longer_same_start",
            "longer_new_start",
        ):
            subset = []
            for row in rows:
                if group != "all" and row["observed"]["baseline"] != group:
                    continue
                d = row["source_bpe"] - row["prior_bpe"]
                kind = "longer" if d > 0 else "shorter" if d < 0 else "equal"
                refined = row.get("split")
                same = refined and refined["start"] == row["start"]
                tag = kind + ("_same_start" if same else "_new_start")
                if direction in ("all", kind, tag):
                    subset.append(row)
            paired = [r for r in subset if r["split"]]
            if not paired:
                continue
            doc = [r["group_id"] for r in paired]
            for channel in ("first", "full"):
                raw = [r[channel] for r in paired]
                alt = [r["split"][channel] for r in paired]

                def late(x):
                    return x["late_target"] - x["late_remote"]

                def inc(x, y):
                    return y["intact"] - x["intact"]

                def visual(x):
                    return x["far"] - x["near"]

                effects = [inc(x, y) for x, y in zip(raw, alt, strict=True)]
                lo, hi = paired_interval(effects, doc)
                late_change = [late(y) - late(x) for x, y in zip(raw, alt, strict=True)]
                a, b = paired_interval(late_change, doc)
                delta = [visual(y) - visual(x) for x, y in zip(raw, alt, strict=True)]
                c, d = paired_interval(delta, doc)
                yield dict(
                    state=group,
                    pieces=direction,
                    channel=channel,
                    n=len(subset),
                    paired=len(paired),
                    groups=len(set(doc)),
                    equal_length=sum(
                        r["split"]["lengths"][0] == r["split"]["lengths"][1] for r in paired
                    ),
                    changed=sum(r["split"]["changed"] for r in paired),
                    native=fmean(x["intact"] for x in raw),
                    split=fmean(x["intact"] for x in alt),
                    delta=fmean(effects),
                    lo=lo,
                    hi=hi,
                    native_source=sum(x["intact"] > 0 for x in raw),
                    split_source=sum(x["intact"] > 0 for x in alt),
                    crosses_up=sum(
                        x["intact"] < 0 < y["intact"] for x, y in zip(raw, alt, strict=True)
                    ),
                    crosses_down=sum(
                        x["intact"] > 0 > y["intact"] for x, y in zip(raw, alt, strict=True)
                    ),
                    native_late=fmean(map(late, raw)),
                    split_late=fmean(map(late, alt)),
                    late_delta=fmean(late_change),
                    late_lo=a,
                    late_hi=b,
                    split_near=fmean(x["near"] for x in alt),
                    split_far=fmean(x["far"] for x in alt),
                    split_near_source=sum(x["near"] > 0 for x in alt),
                    split_far_source=sum(x["far"] > 0 for x in alt),
                    native_sensitivity=fmean(map(visual, raw)),
                    split_sensitivity=fmean(map(visual, alt)),
                    interaction=fmean(delta),
                    interaction_lo=c,
                    interaction_hi=d,
                )


def write(path, results):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        for r in results:
            writer.writerow({k: round(v, 7) if isinstance(v, float) else v for k, v in r.items()})
    print(len(results), "rows", path)


def coverage_summary(rows):
    """Pair the first vs full response to *identical* near and shifted real-image views."""
    for key in (
        "all",
        "delayed",
        "neither_started",
        "incomplete",
        "unequal_suffix",
        "same_extent",
        "partial",
    ):
        kinds = {"neither_started", "incomplete"} if key == "delayed" else {key}
        subset = [r for r in rows if key == "all" or r["extent"] in kinds]
        tight = [
            r
            for r in subset
            if r["locator"] == "ctc"
            and not r["overlap"]
            and r["ink_ratio"]
            and 0.8 <= r["ink_ratio"] <= 1.25
        ]
        for label, sub in [("all", subset), ("located", tight)]:
            if not sub:
                continue
            doc = [r["group_id"] for r in sub]

            def score(stop, sub=sub):
                return [r[stop]["far"] - r[stop]["near"] for r in sub]

            first, full = score("first"), score("full")
            delta = [b - a for a, b in zip(first, full, strict=True)]
            lo, hi = paired_interval(delta, doc)
            yield dict(
                subset=label,
                extent=key,
                n=len(sub),
                groups=len(set(doc)),
                first=fmean(first),
                full=fmean(full),
                delta=fmean(delta),
                lo=lo,
                hi=hi,
                positive=sum(v > 0 for v in delta),
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--boundaries", type=Path)
    p.add_argument(
        "--coverage", type=Path, help="Group natural controls by native first-token extent."
    )
    p.add_argument("--pool", nargs="+", default=["vis_check", "vis_probe"])
    args = p.parse_args()
    data = defaultdict(dict)
    for folder in args.folders:
        data[folder.name][folder.parent.name] = load_reports(folder)
        if args.coverage:
            from measure_glyph_pairs import add_coverage

            metadata = read(folder / "annotation_probe.json")
            probes = [
                (r, contrast(r, s))
                for r in read_rows(folder.parent / "manifest.jsonl")
                for s in r["spans"]
            ]
            add_coverage(metadata["model"]["path"], data[folder.name][folder.parent.name], probes)
    results, paths, extents = [], [], []
    for model, suites in sorted(data.items()):
        if len(args.pool) > 1 and all(s in suites for s in args.pool):
            seen = set()
            pool = []
            for s in args.pool:
                ids = {r["group_id"] for r in suites[s]}
                if seen & ids:
                    raise ValueError("Document overlap in pooled diagnostic")
                seen.update(ids)
                pool.extend(suites[s])
            suites["+".join(args.pool)] = pool
        for suite, rows in sorted(suites.items()):
            results.extend(dict(model=model, suite=suite, **x) for x in summary(rows))
            if args.boundaries:
                paths.extend(dict(model=model, suite=suite, **x) for x in boundary_summary(rows))
            if args.coverage:
                extents.extend(dict(model=model, suite=suite, **x) for x in coverage_summary(rows))
    write(args.output, results)
    if args.boundaries:
        write(args.boundaries, paths)
    if args.coverage:
        write(args.coverage, extents)


if __name__ == "__main__":
    main()

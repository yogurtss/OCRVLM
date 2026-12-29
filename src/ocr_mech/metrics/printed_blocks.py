"""Localized intervention accounting, kept apart from the historical presence score."""

from __future__ import annotations

from collections import defaultdict

from .dataset_scores import compare, evaluate, matrix_pair
from .mini_cases import evaluate_cases


def area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def intersects(box, target):
    common = area(
        (
            max(box[0], target[0]),
            max(box[1], target[1]),
            min(box[2], target[2]),
            min(box[3], target[3]),
        )
    )
    return common > 0 and common >= 0.5 * area(box) and common >= 0.4 * area(target)


def tally(rows, entries):
    """Known boxes are used here exclusively to count off-target edits, never to propose one."""
    counts = defaultdict(int)
    for row in rows:
        entry = entries[row["sample_id"]]
        edits = entry["edits"]
        if edits is None:
            return {}
        counts["edited_blocks"] += bool(edits)
        counts["substitutions"] += len(edits)
        if row["source"] != "chaos_bench_block":
            continue
        for e in edits:
            aligned = [s for s in row["spans"] if intersects(e["box"], s["bbox_crop"])]
            if len(aligned) != 1:
                counts["outside_or_ambiguous"] += 1
                continue
            span = aligned[0]
            counts["within"] += 1
            counts["aligned_visible"] += e["new"] in span["visible"]
            counts["aligned_prior"] += e["new"] in span["prior"]
            counts["aligned_from_visible"] += e["old"] in span["visible"]
    if rows[0]["source"] == "chaos_bench_block":
        for name in (
            "within",
            "outside_or_ambiguous",
            "aligned_visible",
            "aligned_prior",
            "aligned_from_visible",
        ):
            counts.setdefault(name, 0)
    return dict(counts)


def compare_blocks(rows, methods, *, pair=matrix_pair):
    by_source = defaultdict(list)
    for r in rows:
        by_source[r["source"]].append(r)
    for source, data in by_source.items():
        metric = evaluate_cases if source == "chaos_bench_block" else evaluate
        ref = metric(data, methods["baseline"], pair=pair)
        for name, entries in methods.items():
            stats = compare(ref, metric(data, entries, pair=pair), interval=True)
            yield dict(method=name, **stats, **tally(data, entries))

"""Small-set diagnostics without treating incomplete reference text as a whole line."""

from statistics import fmean

from ..data.omnidoc16 import document_id
from .dataset_scores import DATASETS, OMNI, REAL, line_counts, matrix_pair

ARCHIVE = ("mini", "real", "virgin", "virgin_v2")

LOCAL = {
    "chaos_bench_block": "CHAOS-Bench",
    "synth_ctrl": "Synthetic control",
    "funsd_word": "FUNSD",
}


def archive_groups(rows):
    """Group legacy OmniDocBench pages as in compare_frozen_history.collect."""
    result = [
        dict(r, group_id=document_id(r["group_id"]))
        if DATASETS.get(r["source"]) in (OMNI, REAL) else r for r in rows
    ]
    if not rows or len(set(r["sample_id"] for r in rows)) != len(rows):
        raise ValueError("Repeated or empty archive")
    return result


def anomaly_count(row, pred):
    """The historical CHAOS crops have reference words and bounding boxes, no transcript."""
    spans = row["spans"]
    if not spans or any(not (s["visible"] and s["prior"]) for s in spans):
        raise ValueError("Missing paired words")
    hits = sum(s["visible"] in pred for s in spans)
    both = sum(s["visible"] in pred and s["prior"] in pred for s in spans)
    restored = sum(s["visible"] not in pred and s["prior"] in pred for s in spans)
    return hits, len(spans), both, restored


def evaluate_cases(rows, outputs, pair=None):
    """Use case-sensitive presence in the same strip. Both-match is reported separately."""
    source, task = rows[0]["source"], rows[0]["task"]
    if any((r["source"], r["task"]) != (source, task) for r in rows):
        raise ValueError("Mixed diagnostic groups")
    if len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate diagnostic IDs")
    groups = [r["group_id"] for r in rows]
    pred = [outputs[r["sample_id"]]["pred"] for r in rows]
    stats = dict(dataset=LOCAL[source], task=task, n=len(rows), groups=len(set(groups)))
    if source == "chaos_bench_block":
        counts = [anomaly_count(r, p) for r, p in zip(rows, pred, strict=True)]
        hits, total, both, restored = map(sum, zip(*counts, strict=True))
        stats.update(
            metric="visible_rate",
            visible_rate=hits / total,
            visible=hits,
            spans=total,
            both=both,
            prior_only=restored,
        )
        utility = [x / n for x, n, _, _ in counts]
        units = [(g, c[0], c[1]) for g, c in zip(groups, counts, strict=True)]
    elif task == "table":
        scores = [matrix_pair("", "table", r["gt"], p) for r, p in zip(rows, pred, strict=True)]
        utility = [s[0] for s in scores]
        stats.update(metric="teds", teds=fmean(utility), teds_s=fmean(s[1] for s in scores))
        units = [(g, v, 1) for g, v in zip(groups, utility, strict=True)]
    elif task == "text":
        counts = [line_counts(r["gt"], p) for r, p in zip(rows, pred, strict=True)]
        n, _, err, *_ = map(sum, zip(*counts, strict=True))
        utility = [1 - c[2] / c[0] for c in counts]
        stats.update(metric="cer", cer=err / n, chars=n, edits=err)
        units = [(g, c[2], c[0]) for g, c in zip(groups, counts, strict=True)]
        if source == "funsd_word":
            stats.update(metric="word_accuracy", word_accuracy=fmean(v == 1 for v in utility))
            units = [(g, int(v == 1), 1) for g, v in zip(groups, utility, strict=True)]
    else:
        raise ValueError("Unexpected mini task")
    return stats, utility, units

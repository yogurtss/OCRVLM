"""Within-image effects of the same line mask on two different frozen readers."""

from __future__ import annotations

from collections import Counter

from .dataset_scores import CASIA, DATASETS, VIS, line_counts, paired_ci
from .paired_blocks import exchange, holm


FOCUS = frozenset({"transfer", "cells"})
TESTS = ("additional_mask_gain", "vlm_vs_pp6", "joint_vs_pp6")
DIRECT = ("baseline", "grid_line", "grid_fields")


def outcomes(rows, predictions, *, interaction=False):
    """Use raw error totals for normal contrasts and saved edits for an interaction."""
    if not rows or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Expected distinct complete line inputs")
    dataset = DATASETS[rows[0]["source"]]
    if dataset not in (CASIA, VIS) or any(DATASETS[r["source"]] != dataset for r in rows):
        raise ValueError("Score one line source at a time")
    if len(predictions) != (4 if interaction else 2):
        raise ValueError("Unexpected number of paired predictions")
    groups = Counter()
    zero, gains = [], []
    left = right = chars = changed = rescued = harmed = 0
    for row in rows:
        group, key, gt = row["group_id"], row["sample_id"], row["gt"]
        if not group or not gt:
            raise ValueError("Missing group or transcription")
        text = [values[key] for values in predictions]
        errors = [line_counts(gt, s)[2] for s in text]
        if interaction:
            a, b = errors[0] - errors[1], errors[2] - errors[3]
            saving = b - a
        else:
            a, b = errors
            saving = a - b
            changed += text[0] != text[1]
            rescued += a > 0 and b == 0
            harmed += a == 0 and b > 0
        left += a
        right += b
        chars += len(gt)
        groups[group] += saving
        zero.append((group, 0, len(gt)))
        gains.append((group, saving, len(gt)))
    saved = sum(groups.values())
    ci_low, ci_high = paired_ci(zero, gains)
    metric = "saved_fraction" if interaction else ("ar" if dataset == CASIA else "cer")

    def score(errors):
        return 1 - errors / chars if metric == "ar" else errors / chars

    return dict(
        dataset=dataset, metric=metric, n=len(rows), groups=len(groups), chars=chars,
        count_before=left, count_after=right, before=score(left), after=score(right),
        saved=saved, gain=saved / chars, ci_low=ci_low, ci_high=ci_high,
        changed=None if interaction else changed, rescued=None if interaction else rescued,
        harmed=None if interaction else harmed,
        winning_groups=sum(v > 0 for v in groups.values()),
        losing_groups=sum(v < 0 for v in groups.values()),
        saved_without_best=saved - max(0, max(groups.values())),
        probability=exchange(groups.values()),
    )


def compare(rows, pp6, tables):
    """Test PP6 alone once, preserving any disagreements with the logged PP6 reads."""
    keys = {r["sample_id"] for r in rows}
    if not tables or keys != pp6.keys() or len(keys) != len(rows) or not rows:
        raise ValueError("Incomplete or repeated paired inputs")
    for systems in tables.values():
        if any(systems[t].keys() != keys for t in DIRECT):
            raise ValueError("VLM and auxiliary sample sets differ")
        for k in keys:
            if any(systems[t][k]["masked_input"] != pp6[k]["masked"] for t in DIRECT[1:]):
                raise ValueError("Different mask decisions")
    capped = {k for k in keys if any(s["baseline"][k]["at_limit"] for s in tables.values())}
    p = {k: pp6[k]["raw"] for k in keys}
    q = {k: pp6[k]["pred"] for k in keys}
    for part, selected in (("all", rows), ("uncapped", [r for r in rows if r["sample_id"] not in capped])):
        if not selected:
            continue
        ids = [r["sample_id"] for r in selected]
        info = dict(subset=part, masks=sum(pp6[k]["masked"] for k in ids))
        yield dict(model="pp6", comparison="pp6_mask", **info, **outcomes(selected, [p, q]))
        for model, systems in tables.items():
            a, b, c = [{k: systems[t][k]["pred"] for k in ids} for t in DIRECT]
            logged = {k: systems["grid_fields"][k].get("line_read") for k in ids}
            observed = [k for k, value in logged.items() if value is not None]
            for name, pair in (
                ("vlm_mask", [a, b]),
                ("additional_mask_gain", [p, q, a, b]),
                ("vlm_vs_pp6", [q, b]),
                ("joint_vs_pp6", [q, c]),
                ("joint_vs_vlm", [b, c]),
            ):
                yield dict(
                    model=model, comparison=name, **info, logged=len(observed),
                    drift=sum(logged[k] != q[k] for k in observed),
                    **outcomes(selected, pair, interaction=name == "additional_mask_gain"),
                )


def adjust(results, models):
    """Adjust only the four named sources on the primary device, once each."""
    tests = []
    for r in results:
        p = r.pop("probability")
        if (r["device"] == "cuda:0" and r["subset"] == "all" and r["cohort"] in FOCUS
                and r["comparison"] in (*TESTS, "pp6_mask")):
            r.update(p_exact=str(p), p=float(p))
            tests.append((r, p))
    if not tests:
        return
    design = [("pp6", "pp6_mask"), *((m, c) for m in models for c in TESTS)]
    expected = {(g, d, m, c) for g in FOCUS for d in (CASIA, VIS) for m, c in design}
    observed = {(r["cohort"], r["dataset"], r["model"], r["comparison"]) for r, _ in tests}
    if observed != expected or len(tests) != len(expected):
        raise ValueError("Incomplete or duplicated paired family")
    for (row, _), p in zip(tests, holm([v for _, v in tests]), strict=True):
        row["p_holm"] = float(p)

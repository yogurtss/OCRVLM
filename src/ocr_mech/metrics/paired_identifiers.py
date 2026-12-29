"""Evaluate each registered pair once, averaging both marker assignments first."""

from __future__ import annotations

from collections import defaultdict
from statistics import fmean, median

from ..interventions.line_scope import letters
from ..tracing.paired_identifiers import EXTRA
from .behavior import distance
from .line_identifiers import extractions, factors, first_read, first_side
from .requested_line import classify
from .stop_probe import _estimate


def _alternatives(item, labels, permutation, index):
    base = extractions(item, labels, permutation, index)
    native = item["original"]
    lines = [s.strip() for s in native["pred"].splitlines() if s.strip()]
    base["split"] = (lines[index] if len(lines) > index else "", native)
    for method in ("masked", "cropped"):
        rec = item[method][index]
        base[method] = (rec["pred"].strip(), rec)
    return base


def evaluate_pair(item, labels, targets):
    if len(targets) != 2 or any(not letters(t) for t in targets):
        raise ValueError("Need two nonempty targets")
    if len(labels) != 2 or len(set(labels)) != 2:
        raise ValueError("Need distinct markers")
    metrics = defaultdict(list)
    shifts = {v: first_side(reads, *targets) for v, reads in item["forced"].items()}
    for name, score in factors(shifts).items():
        metrics["interaction", name, "first"].append(score)
    for name in EXTRA:
        metrics["interaction", name, "first"].append((shifts["home"] - shifts[name]) / 2)
    for perm in range(2):
        selections = [_alternatives(item, labels, perm, index) for index in (0, 1)]
        joined = {"full": item["original"]["pred"].strip()}
        for method in selections[0]:
            checks, parts = [], []
            for index, role in enumerate(("top", "bottom")):
                text, source = selections[index][method]
                target, other = targets[index], targets[1 - index]
                scores = classify(text, target, other)
                first = first_read(text, target, other)
                scores.update(
                    first=int(first == 1),
                    wrong_first=int(first == -1),
                    truncated=int(source["truncated"]),
                    empty=int(not text),
                    exact=int(text == target),
                    cer=distance(text, target) / len(target),
                    content_cer=scores["edits"] / len(letters(target)),
                )
                for key, value in scores.items():
                    for group in (role, "balanced"):
                        metrics[group, method, key].append(value)
                checks.append(scores)
                parts.append(text)
            if method != "full":
                joined[method] = "\n".join(parts)
            for label, key in (("switch", "requested"), ("first_switch", "first")):
                metrics["balanced", method, label].append(checks[0][key] * checks[1][key])
        # A full-page output is scored once, without a reference-dependent line split.
        truth = "\n".join(targets)
        for name, text in joined.items():
            metrics["page", name, "cer"].append(distance(text, truth) / len(truth))
            metrics["page", name, "content_cer"].append(
                distance(letters(text), letters(truth)) / len(letters(truth))
            )
    return {k: fmean(v) for k, v in metrics.items()}


def summarize(items, rows, labels, model):
    if len(items) != len(rows) or not rows:
        raise ValueError("Expected one record per pair")
    if len({r["group_id"] for r in rows}) != len(rows):
        raise ValueError("File blocks overlap")
    scores = []
    for record, row in zip(items, rows, strict=True):
        targets = [row["meta"]["first"], row["meta"]["second"]]
        if record["id"] != row["sample_id"] or row["gt"] != "\n".join(targets):
            raise ValueError("Mismatched pair")
        scores.append(evaluate_pair(record, labels, targets))
    ratios = [x for item in items for x in item["control_ratios"]]
    meta = dict(
        model=model,
        n=len(rows),
        min_cols=min(item["columns"] for item in items),
        max_cols=max(item["columns"] for item in items),
        min_ratio=min(ratios),
        max_ratio=max(ratios),
        median_norm_ratio=median(
            item["shifts"]["margin"] / max(item["shifts"]["body"], 1e-9) for item in items
        ),
        max_drift=max(item["drift"] for item in items),
        duplicate_errors=sum(not item["duplicate"] for item in items),
    )
    for group, method, metric in sorted(scores[0]):
        refs = [""]
        if method == "prefix_cut" and group in {"balanced", "page"}:
            refs += ["scan", "split", "lines", "cropped", "masked", "prefix", "no_marks"]
            if group == "page":
                refs.append("full")
        if group == "interaction" and method == "margin":
            refs += ["body", *EXTRA]
        for ref in refs:
            differences = [
                x[group, method, metric] - (x[group, ref, metric] if ref else 0.0) for x in scores
            ]
            yield dict(
                **meta,
                group=group,
                method=method,
                metric=metric,
                reference=ref,
                **_estimate(differences),
            )

"""Counterbalanced label effects in two-row OCR. The annotation is used only here."""

from __future__ import annotations

from collections import defaultdict
from statistics import fmean, median

from ..experiments.requested_line import ORDERS
from ..interventions.line_scope import letters
from ..interventions.tagged_lines import extract
from .behavior import distance
from .line_overlap import tokens
from .requested_line import classify
from .stop_probe import _estimate


def first_read(text, top, bottom):
    """Direction of the earliest identifiable four-gram, including outputs that read both."""
    a, b = set(tokens(top)), set(tokens(bottom))
    for gram in tokens(text):
        if (gram in a) != (gram in b):
            return 1 if gram in a else -1
    return 0


def factors(values):
    """Distribute a full reversal over the left margin and the rest, averaging both orders."""
    h, s, m, c = (values[key] for key in ("home", "swapped", "margin_swap", "body_swap"))
    return dict(
        total=(h - s) / 2,
        margin=((h - m) + (c - s)) / 4,
        body=((h - c) + (m - s)) / 4,
        no_labels=values["unmarked"],
        home=h,
        swapped=s,
        swapped_margin=m,
        swapped_body=c,
    )


def first_side(reads, a, b):
    u, v = (first_read(x["pred"], a, b) for x in reads)
    return (u - v) / 2


def extractions(record, labels, perm, index):
    """Each branch sees only its own text, code and the known label placement."""
    view = ("home", "swapped")[perm]
    j = index ^ perm
    raw = record["forced"][view][j]
    other = record["forced"][view][1 - j]
    unmarked = record["forced"]["unmarked"][j]
    native = record["native"][view]
    flat = record["native"]["unmarked"]
    lines = [s.strip() for s in flat["pred"].splitlines() if s.strip()]

    def cut(sample, supplied):
        return extract(sample["pred"], labels[j], labels, supplied=supplied)

    return dict(
        prefix=(raw["pred"].strip(), raw),
        prefix_cut=(cut(raw, True), raw),
        prefix_newline=(raw["pred"].strip().partition("\n")[0], raw),
        opposite=(cut(other, True), other),
        no_marks=(cut(unmarked, True), unmarked),
        scan=(cut(native, False), native),
        lines=(lines[index] if len(lines) > index else "", flat),
        full=(flat["pred"].strip(), flat),
    )


def pair_scores(record, pair, labels):
    summary = defaultdict(list)
    for order in ORDERS:
        item = record["trials"][order]
        a, b = [r["gt"] for r in (pair if order == "ab" else pair[::-1])]
        shifts = {k: first_side(v, a, b) for k, v in item["forced"].items()}
        for key, val in factors(shifts).items():
            summary["interaction", key, "first"].append(val)
        for perm in (0, 1):
            both = defaultdict(list)
            for j, (role, gt, other) in enumerate((("top", a, b), ("bottom", b, a))):
                for method, (out, source) in extractions(item, labels, perm, j).items():
                    stats = classify(out, gt, other)
                    signed = first_read(out, gt, other)
                    stats.update(
                        first=int(signed > 0),
                        wrong_first=int(signed < 0),
                        truncated=int(source["truncated"]),
                        empty=int(not out),
                        exact=int(out == gt),
                        cer=distance(out, gt) / max(len(gt), 1),
                        content_cer=stats["edits"] / max(len(letters(gt)), 1),
                    )
                    for metric, value in stats.items():
                        summary[role, method, metric].append(value)
                        summary["balanced", method, metric].append(value)
                    both[method].append(stats)
            for method, (t, u) in both.items():
                summary["balanced", method, "switch"].append(t["requested"] * u["requested"])
                summary["balanced", method, "first_switch"].append(t["first"] * u["first"])
    return {k: fmean(v) for k, v in summary.items()}


def summarize(records, pairs, model, labels):
    if not records or len(records) != len(pairs):
        raise ValueError("Need complete identifier data")
    sample = []
    trials = []
    for record, pair in zip(records, pairs, strict=True):
        if record["ids"] != [r["sample_id"] for r in pair]:
            raise ValueError("Pair mismatch")
        sample.append(pair_scores(record, pair, labels))
        trials.extend(record["trials"].values())
    if any(r.keys() != sample[0].keys() for r in sample):
        raise ValueError("Missing identifier control")
    if len({(tuple(t["grid"]), t["columns"]) for t in trials}) != 1:
        raise ValueError("Intended to compare equal feature grids")
    meta = dict(
        model=model,
        n=len(records),
        images=len(trials),
        assignments=2 * len(trials),
        requests=4 * len(trials),
        rows=trials[0]["grid"][0],
        cols=trials[0]["grid"][1],
        margin_cols=trials[0]["columns"],
        drift=max(t["drift"] for t in trials),
        duplicate_errors=sum(not t["duplicate"] for t in trials),
        median_norm_ratio=median(
            t["shifts"]["margin"] / max(t["shifts"]["body"], 1e-9) for t in trials
        ),
    )
    for key in sorted(sample[0]):
        role, method, metric = key
        refs = [""]
        if method == "prefix_cut":
            refs += ["scan", "lines", "prefix", "no_marks", "opposite", "prefix_newline"]
        if role == "interaction" and method == "margin":
            refs += ["body"]
        for ref in refs:
            contrast = [r[key] - (r[role, ref, metric] if ref else 0.0) for r in sample]
            yield dict(
                **meta,
                role=role,
                method=method,
                metric=metric,
                reference=ref,
                **_estimate(contrast),
            )

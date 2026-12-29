"""Separate the proposal upper bound, decision quality and loss of initially correct lines."""

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from compare_span_rules import PREVIOUS, matched_first, matched_whole, union, write_results
from scipy.stats import binomtest

from ocr_mech.interventions.span_fusion import lattice
from ocr_mech.metrics.behavior import distance
from ocr_mech.metrics.faithful import transitions
from ocr_mech.metrics.public_mini import compact, paired_interval, summarize, text_content

BATCHES = [PREVIOUS, ["vis_extent", "hwdb_extent"], ["vis_cover"]]


def pool(base, record, alternate="line_read", protect=True):
    if not record.get("scores"):
        return [base]
    variants = lattice(base, record[alternate], record["regions"])
    return [s for i, s in enumerate(variants) if not protect or (i & record["content"]) == i]


def bottlenecks(rows, data):
    """Audit only original errors. References cannot enter inference or scores."""
    totals = Counter()
    for row in rows:
        k = row["sample_id"]
        gt = compact(row["gt"])
        b = data["baseline"][k]["pred"]
        if compact(b) == gt:
            continue
        c = data["cover_lines"][k]
        options = {compact(s) for s in pool(b, c)}
        if gt in options:
            totals["recovered" if compact(c["pred"]) == gt else "decision"] += 1
            continue
        if compact(c["pred"]) == gt:
            raise ValueError(f"Selection outside the pool for {k}")
        if gt in {compact(s) for s in pool(b, c, protect=False)}:
            totals["unprotect"] += 1
        if "view_fusion" in data:
            view = data["view_fusion"][k]
            if gt in {compact(s) for s in pool(b, view, "alternate")}:
                totals["extra_view"] += 1
        target = text_content(gt)
        if target == text_content(compact(b)):
            totals["correct_content"] += 1
        elif any(target == text_content(s) for s in options):
            totals["content_available"] += 1
        elif c.get("scores"):
            totals["no_correct_combination"] += 1
        elif c.get("reason") == "agreement" and c.get("line_read") == b:
            totals["agreement"] += 1
        else:
            totals["other_abstention"] += 1
    keys = (
        "recovered",
        "decision",
        "correct_content",
        "content_available",
        "no_correct_combination",
        "agreement",
        "other_abstention",
    )
    return dict(
        n=len(rows),
        original_errors=sum(totals[k] for k in keys),
        **{k: totals[k] for k in keys},
        extra_unprotected=totals["unprotect"],
        extra_view=totals["extra_view"] if "view_fusion" in data else None,
    )


def augment(rows, data):
    """Only pool_oracle consults the target, never use its output in a decoder."""
    base = data["baseline"]
    cover = data["cover_lines"]
    # Keep the same candidates but match the number of changes of cover_lines, not span_fusion.
    comp = dict(baseline=base, span_fusion=cover)
    data.update(budget_first=matched_first(rows, comp), budget_whole=matched_whole(rows, comp))
    direct = {}
    oracle = {}
    for r in rows:
        k = r["sample_id"]
        original = base[k]["pred"]
        c = cover[k]
        if (
            c.get("scores") != data["span_fusion"][k].get("scores")
            and c.get("reason") != "uncertain_line_count"
        ):
            raise ValueError(f"Score drift at {k}")
        direct[k] = dict(base[k], pred=data["span_fusion"][k].get("line_read") or original)
        options = pool(original, c)
        target = compact(r["gt"])
        best = min(options, key=lambda y, t=target: distance(t, compact(y)))
        oracle[k] = dict(base[k], pred=best)
    data.update(auxiliary_read=direct, pool_oracle=oracle)
    data.update(digit_controls(base, cover))


def digit_controls(base, cover):
    """Post-hoc abstention controls, with no labels or assumptions about truth."""
    count, exact = {}, {}
    for k, item in cover.items():
        a, b = ("".join(t for t in reading["pred"] if t.isdecimal()) for reading in (base[k], item))
        count[k] = item if len(a) == len(b) else base[k]
        exact[k] = item if a == b else base[k]
    return dict(cover_digit_count=count, cover_digits=exact)


def report(rows, data):
    base = data["baseline"]
    candidate = data["cover_lines"]
    known = [r for r in rows if compact(base[r["sample_id"]]["pred"]) == compact(r["gt"])]
    groups = [r["group_id"] for r in known]

    def harm(records):
        return [int(compact(records[r["sample_id"]]["pred"]) != compact(r["gt"])) for r in known]

    def damaged(losses):
        return {k for k, h in zip(groups, losses, strict=True) if h}

    main = harm(candidate)
    current = damaged(main)
    for method in (
        "baseline",
        "auxiliary_read",
        "pool_oracle",
        "span_ctc",
        "span_vlm",
        "span_whole",
        "budget_whole",
        "span_map_content",
        "span_first",
        "budget_first",
        "span_fusion",
        "cover_native",
        "cover_lines",
        "cover_digit_count",
        "cover_digits",
    ):
        ref = data[method]
        sub = summarize(rows, base, ref)
        m = sub["metrics"]["CER"]
        pair = summarize(rows, ref, candidate)
        z = pair["metrics"]["CER"]
        tr = transitions(rows, base, ref)
        other = harm(ref)
        comp = damaged(other)
        n = len(current ^ comp)
        k = len(comp - current)
        harms = [x - y for x, y in zip(main, other, strict=True)]
        lo, hi = paired_interval(harms, groups) if groups else (None, None)
        yield dict(
            method=method,
            n=len(rows),
            groups=sub["groups"],
            changes=sub["changes"],
            cer=m["method"],
            content_cer=sub["metrics"]["content_CER"]["method"],
            wins=m["wins"],
            losses=m["losses"],
            original_correct=len(known),
            rescued=sub["wrong_to_correct"],
            harmed=sub["correct_to_wrong"],
            original_groups=len(set(groups)),
            harm_upper=sub["group_harm_upper95"],
            aligned_source=tr.get("aligned_source"),
            prior_to_source=tr.get("prior_to_source"),
            source_lost=tr.get("source_lost"),
            only_ref_loses=k,
            only_cover_loses=n - k,
            both_lose=len(comp & current),
            two_sided=binomtest(k, n).pvalue if n else 1.0,
            cover_minus_ref_harm_lo=lo,
            cover_minus_ref_harm_hi=hi,
            cover_minus_ref_cer=z["delta"],
            cer_lo=z["ci95"][0],
            cer_hi=z["ci95"][1],
            cover_vs_ref_wins=z["wins"],
            cover_vs_ref_losses=z["losses"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("matrix", type=Path)
    p.add_argument("--models", nargs="+", default=["paddle18", "paddle16", "ovis"])
    p.add_argument(
        "--suites", nargs="+", help="Use just this group of suites instead of three local cohorts"
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--bottlenecks", type=Path, help="Partition the original errors by candidate coverage"
    )
    p.add_argument(
        "--include-views",
        action="store_true",
        help="Require view_fusion traces for all requested suites",
    )
    args = p.parse_args()
    values = []
    errors = []
    for suite in [args.suites] if args.suites else BATCHES:
        for model in args.models:
            names = ["cover_lines", "view_fusion"] if args.include_views else ["cover_lines"]
            rows, systems = union(args.matrix, model, suite, names, minimal=True)
            augment(rows, systems)
            if args.bottlenecks:
                errors.append(
                    dict(model=model, suites="+".join(suite), **bottlenecks(rows, systems))
                )
            values.extend(
                dict(model=model, suites="+".join(suite), **r) for r in report(rows, systems)
            )
    write_results(args.output, values)
    if args.bottlenecks:
        write_results(args.bottlenecks, errors)

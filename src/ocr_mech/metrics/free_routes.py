"""Measure what was actually copied after replacing prefill state on full two-line images."""

from collections import defaultdict
from statistics import fmean

from ..experiments.requested_line import ORDERS, ROLES
from ..interventions.line_scope import letters
from .requested_line import classify
from .stop_probe import _estimate


def foreign(pred, originals, unrelated):
    def grams(s):
        text = letters(s)
        return {text[i : i + 4] for i in range(len(text) - 3)}

    original = set().union(*(grams(r["gt"]) for r in originals))
    donor = set().union(*(grams(r["gt"]) for r in unrelated))
    return int(bool(grams(pred) & (donor - original)))


def score_pair(record, pair, donor):
    if record["ids"] != [r["sample_id"] for r in (*pair, *donor)]:
        raise ValueError("Wrong source images for route comparison")
    measures = defaultdict(list)
    for order in ORDERS:
        target = pair if order == "ab" else pair[::-1]
        all_reads = record["trials"][order]["predictions"]
        names = ["full"] + [k[4:] for k in all_reads if k.startswith("top.")]
        for name in names:
            selected = []
            for i, role in enumerate(ROLES):
                x = all_reads["full" if name == "full" else role + "." + name]
                stats = classify(x["pred"], target[i]["gt"], target[1 - i]["gt"])
                selected.append(
                    dict(
                        **stats,
                        truncated=int(x["truncated"]),
                        foreign=foreign(x["pred"], pair, donor),
                    )
                )
            summary = {k: fmean(s[k] for s in selected) for k in selected[0]}
            summary.update(
                top=selected[0]["requested"],
                bottom=selected[1]["requested"],
                switch=selected[0]["requested"] * selected[1]["requested"],
            )
            measures[name].append(summary)
    return {
        name: {k: fmean(s[k] for s in orders) for k in orders[0]}
        for name, orders in measures.items()
    }


def paired_units(per_pair):
    """Each pair is donor for exactly one other pair. Resample these pairs together."""
    if not per_pair or len(per_pair) % 2:
        raise ValueError("Need paired two-line comparisons")
    return [(x + y) / 2 for x, y in zip(per_pair[::2], per_pair[1::2], strict=True)]


def summarize(records, pairs, model, native=None):
    if len(records) != len(pairs) or not pairs or len(pairs) % 2:
        raise ValueError("Incomplete donor blocks")
    samples = [score_pair(row, pairs[i], pairs[i ^ 1]) for i, row in enumerate(records)]
    conditions = list(samples[0])
    if any(set(r) != set(conditions) for r in samples):
        raise ValueError("Missing cache interventions")
    trials = [trial for r in records for trial in r["trials"].values()]
    checks = dict(
        identity_max=max(row["identity"] for row in trials),
        duplicate_max=max(row["duplicate"] for row in trials),
        duplicate_disagreements=sum(
            row["predictions"]["full"]["ids"] != row["predictions"]["duplicate"]["ids"]
            for row in trials
        ),
    )
    if native is not None:
        agreement = defaultdict(list)
        for ref, row in zip(native, records, strict=True):
            if [ref["a"], ref["b"]] != row["ids"][:2]:
                raise ValueError("Different native endpoint source")
            for order in ORDERS:
                endpoints = ref["trials"][order]["native"]
                results = row["trials"][order]["predictions"]
                agreement["full"].append(results["full"]["ids"] == endpoints["full"][0]["ids"])
                for i, role in enumerate(ROLES):
                    agreement["isolated"].append(
                        results[role + ".isolated"]["ids"] == endpoints["isolated"][i]["ids"]
                    )
        for condition, values in agreement.items():
            checks[condition + "_matches"] = sum(values)
            checks[condition + "_compared"] = len(values)

    def estimate(method, reference, metric):
        differences = [
            row[method][metric] - (row[reference][metric] if reference else 0) for row in samples
        ]
        return dict(
            model=model,
            pairs=len(samples),
            groups=len(samples) // 2,
            method=method,
            reference=reference,
            metric=metric,
            **_estimate(paired_units(differences)),
            **checks,
        )

    non_image = "non_image" if "memory" in conditions else "prompt"
    for name in conditions:
        for metric in samples[0][name]:
            yield estimate(name, "", metric)
    for method, reference in (
        ("isolated", "full"),
        ("image", non_image),
        (non_image, "donor_" + non_image),
        ("image", "donor_image"),
        ("isolated", "image"),
    ):
        for metric in ("requested", "top", "bottom", "switch", "foreign", "edits"):
            yield estimate(method, reference, metric)

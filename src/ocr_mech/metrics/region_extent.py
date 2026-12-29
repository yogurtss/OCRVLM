"""Document diagnostics. Keep coverage and length distinct from page-level Edit."""

from ..interventions.line_scope import letters


def coverage_counts(rows, predictions):
    counts = dict(
        eligible=0,
        first_four=0,
        last_four=0,
        prefix_short=0,
        shortfall=0,
        excess=0,
        original_letters=0,
        expanded=0,
        retried=0,
        stop_checks=0,
    )
    limits = []
    for row in rows:
        prediction = predictions[row["sample_id"]]
        a, b = letters(row["gt"]), letters(prediction["pred"])
        if "at_limit" in prediction:
            limits.append(prediction["at_limit"])
        counts["expanded"] += int(prediction.get("reason") in ("expanded", "extended"))
        counts["retried"] += int(prediction.get("reason") == "retry")
        counts["stop_checks"] += int("termination" in prediction.get("observation", {}))
        counts["shortfall"] += max(len(a) - len(b), 0)
        counts["excess"] += max(len(b) - len(a), 0)
        counts["original_letters"] += len(a)
        if len(a) < 4:
            continue
        start = a[:4] == b[:4]
        counts["eligible"] += 1
        counts["first_four"] += int(start)
        counts["last_four"] += int(a[-4:] == b[-4:])
        counts["prefix_short"] += int(start and 3 * len(b) < 2 * len(a))
    if len(limits) == len(rows):
        counts["at_limit"] = sum(limits)
    return counts


def resized_pairs(source, reduced):
    """Return all IDs having a real size difference, including failed transcriptions."""
    a, b = ({r["sample_id"]: r for r in rows} for rows in (source, reduced))
    if len(a) != len(source) or len(b) != len(reduced) or a.keys() != b.keys():
        raise ValueError("Unmatched thumbnail study")
    keep = set()
    for k in a:
        if any(a[k][f] != b[k][f] for f in ("gt", "group_id", "source", "task", "meta")):
            raise ValueError("Different reference or region")
        if a[k]["dimensions"] != b[k]["dimensions"]:
            keep.add(k)
        elif a[k]["pixel_sha256"] != b[k]["pixel_sha256"]:
            raise ValueError("Pixels changed at the same resolution")
    return keep

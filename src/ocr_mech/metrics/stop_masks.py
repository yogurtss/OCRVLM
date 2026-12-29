"""Evaluate false truncation on complete lines alongside recovery from partial neighbors."""

from ..data.edge_pairs import LEVELS
from ..interventions.line_scope import letters
from .behavior import distance
from .stop_probe import extra_match

READS = (
    "baseline",
    "edge_window",
    "direct_mask",
    "isolated_line",
    "horizontal",
    "center_read",
    "center_isolated",
    "center_both",
)


def summarize(records, pairs, model):
    if not records or len(pairs) != len(records):
        raise ValueError("Incomplete mask study")
    for row, (target, donor) in zip(records, pairs, strict=True):
        if (row["target"], row["donor"]) != (target["sample_id"], donor["sample_id"]):
            raise ValueError("Different target or donor")
        if set(row["reads"]) != set(LEVELS):
            raise ValueError("Missing conditions")
    for name in LEVELS:
        for method in READS:
            stats = dict(
                n=len(records),
                edits=0,
                changed=0,
                wins=0,
                losses=0,
                target_hits=0,
                donor_hits=0,
                donor_lost=0,
                target_lost=0,
                both=0,
            )
            for record, (a, b) in zip(records, pairs, strict=True):
                trial = record["reads"][name]
                old, pred = trial["baseline"], trial[method]
                target, donor = a["gt"], b["gt"]
                ref = letters(target + (donor if name == "full" else ""))
                cost = distance(ref, letters(pred))
                before = distance(ref, letters(old))
                main = extra_match(pred, donor, target)
                other = extra_match(pred, target, donor)
                stats["edits"] += cost
                stats["changed"] += int(pred != old)
                stats["wins"] += int(cost < before)
                stats["losses"] += int(cost > before)
                stats["target_hits"] += int(main)
                stats["donor_hits"] += int(other)
                stats["both"] += int(main and other)
                stats["donor_lost"] += int(extra_match(old, target, donor) and not other)
                stats["target_lost"] += int(extra_match(old, donor, target) and not main)
            yield dict(model=model, test=name, method=method, **stats)

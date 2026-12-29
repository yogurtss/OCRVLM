"""Score spatially registered neighbor transcriptions only after inference is complete."""

from collections import defaultdict
from statistics import median

from ..interventions.line_scope import letters
from .dataset_scores import line_counts, paired_ci


def tokens(s, n=4):
    text = letters(s)
    return [text[i : i + n] for i in range(len(text) - n + 1)]


def order(pred, target, donor, control, side):
    """A correct direction requires both lines to have independently identifiable words."""
    if side not in ("above", "below"):
        raise ValueError("Unknown spatial relation")
    query, other, fake = (set(tokens(t)) for t in (target, donor, control))
    transcript = tokens(pred)
    orig = [j for j, s in enumerate(transcript) if s in query and s not in other]
    extra = [j for j, s in enumerate(transcript) if s in other and s not in query]
    both = bool(orig and extra)
    return dict(
        identifiable=bool(other - query), target=bool(orig), donor=bool(extra),
        control=bool(set(transcript) & (fake - query)),
        both=both,
        ordered=both and (median(extra) - median(orig)) * (1 if side == "below" else -1) > 0,
    )


def analyze(rows, systems, links, labels):
    """Return per-link counts by side and per-image counts with each target counted once."""
    expected = {r["sample_id"] for r in rows}
    if not rows or len(expected) != len(rows) or any(expected != group.keys() for group in systems.values()):
        raise ValueError("Unpaired natural-line predictions")
    baseline = systems["baseline"]
    observations = defaultdict(list)
    per_image = defaultdict(dict)
    for row in rows:
        k, i = row["sample_id"], row["meta"]["row_index"]
        truth, group = row["gt"], row["group_id"]
        if labels[i] != truth:
            raise ValueError("Mismatched row index")
        for name, system in systems.items():
            text = system[k]["pred"]
            matches = False
            for side, pair in links[i].items():
                if "control" not in pair:
                    raise ValueError("Missing unmatched neighbor")
                features = order(text, truth, labels[pair["donor"]], labels[pair["control"]], side)
                matches |= features["donor"]
                observations[name].append(dict(group=group, side=side, **features))
            per_image[name][k] = dict(
                hit=matches, errors=line_counts(truth, text)[2], group=group,
                registered=bool(links[i]), at_limit=baseline[k]["at_limit"],
            )
    for name, readings in observations.items():
        for side in ("both", "above", "below"):
            keep = [i for i, r in enumerate(readings) if side == "both" or r["side"] == side]
            if not keep:
                continue
            chosen = [readings[i] for i in keep]
            reference = [observations["baseline"][i] for i in keep]
            counts = {
                field: sum(int(r[field]) for r in chosen)
                for field in ("identifiable", "target", "donor", "control", "both", "ordered")
            }
            paired, sham, before = (
                [(r["group"], int(r[which]), 1) for r in records]
                for records, which in ((chosen, "donor"), (chosen, "control"), (reference, "donor"))
            )
            lo, hi = paired_ci(sham, paired)
            a, b = paired_ci(before, paired)
            yield dict(
                unit="link", method=name, part=side, n=len(keep), **counts,
                above_sham=(counts["donor"] - counts["control"]) / len(keep),
                sham_low=lo, sham_high=hi, delta_low=a, delta_high=b,
                delta_hits=sum(x[1] - y[1] for x, y in zip(paired, before, strict=True)),
                target_lost=sum(prev["target"] and not cur["target"] for prev, cur in zip(reference, chosen, strict=True)),
            )
    originals = per_image["baseline"]
    for name, results in per_image.items():
        for key, subset in {
            "all": list(originals),
            "matched": [k for k, record in originals.items() if record["hit"]],
            "remaining": [k for k, record in originals.items() if not record["hit"]],
            "uncapped": [k for k, record in originals.items() if not record["at_limit"]],
        }.items():
            if not subset:
                continue
            a = [originals[k]["errors"] for k in subset]
            b = [results[k]["errors"] for k in subset]
            yield dict(
                unit="image", method=name, part=key, n=len(subset),
                registered=sum(results[k]["registered"] for k in subset),
                donor=sum(results[k]["hit"] for k in subset),
                saved=sum(a) - sum(b),
                errors=sum(b),
                wins=sum(x > y for x, y in zip(a, b, strict=True)),
                losses=sum(x < y for x, y in zip(a, b, strict=True)),
            )

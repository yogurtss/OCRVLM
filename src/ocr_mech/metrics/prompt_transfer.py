"""Pairwise estimates for the prefill intervention and suffix-only application."""

from collections import Counter

from ..interventions.line_scope import letters
from .behavior import distance
from .stop_probe import _estimate, extra_match


def report(model, results, pairs, bias):
    if len(results) != len(pairs) or not results:
        raise ValueError("Incomplete prefill comparison")
    for item, (a, b) in zip(results, pairs, strict=True):
        if (item["target"], item["donor"]) != (a["sample_id"], b["sample_id"]):
            raise ValueError("Mismatched prefill comparison")
    for trial in results[0]["trials"]:
        cases = [r["trials"][trial] for r in results]
        info = dict(
            model=model,
            condition=trial,
            bias=bias,
            n=len(cases),
            identity_max=max(x["identity"] for x in cases),
            prefix_max=max(x["prefix_error"] for x in cases),
            drift_max=max(abs(x["drift"]) for x in cases),
        )
        for site in ("end", "internal_peak"):
            paired = [r[site] for r in cases if r[site]]
            for mode in paired[0] if paired else ():
                deltas = [r[mode] - r["none"] if mode != "none" else r[mode] for r in paired]
                yield dict(
                    info, site=site, mode=mode, n=len(deltas), **_estimate(deltas),
                    above_zero=sum(r[mode] > 0 for r in paired),
                )
        for mode in ("baseline", "positive", "bias"):
            sums, changes = Counter(), []
            for row, (a, b) in zip(cases, pairs, strict=True):
                expected = letters(a["gt"] + (b["gt"] if trial == "full" else ""))
                orig, read = row["predictions"]["baseline"], row["predictions"][mode]
                before, after = (distance(expected, letters(s)) for s in (orig, read))
                changes.append(before - after)
                sums.update(
                    changed=int(orig != read), edits=after, wins=int(after < before),
                    losses=int(after > before), rescued=int(before > 0 == after),
                    harmed=int(after > 0 == before),
                    copies=int(extra_match(read, a["gt"], b["gt"])),
                )
            yield dict(info, site="replay", mode=mode, **_estimate(changes), **sums)

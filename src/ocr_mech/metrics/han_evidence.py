"""Full-line outcomes after interventions on aligned disputed characters only."""

from __future__ import annotations

from collections import Counter, defaultdict

from .dataset_scores import matrix_pair
from .evidence import measure
from ..interventions.han_evidence import disputes, rules


def outputs(rows, current, ctc, observations):
    systems = {"clipped_both": current}
    flags = Counter()
    stats = defaultdict(list)
    seen = set()
    for r in rows:
        k = r["sample_id"]
        before, after = current[k]["pred"], ctc[k]["pred"]
        if k in seen:
            raise ValueError(f"Repeated ID {k}")
        seen.add(k)
        indices = disputes(before, after)
        if not indices:
            continue
        trial = observations[k]
        flags["eligible"] += 1
        flags[trial["reason"]] += 1
        flags["disputes"] += len(indices)
        assigned = set()
        for probe in trial["probes"]:
            j = probe["index"]
            if j not in indices or j in assigned:
                raise ValueError(f"Duplicate or invalid dispute {k}")
            assigned.add(j)
            flags["evaluated"] += 1
            stats["drift"].extend((probe["line"]["drift"], probe["glyph"]["drift"]))
            for name, accept in rules(probe).items():
                out = systems.setdefault(name, {})
                if accept:
                    start = out.get(k, current[k])["pred"]
                    out[k] = dict(pred=start[:j] + after[j] + start[j + 1 :])
    if set(observations) - seen or not seen:
        raise ValueError("Unmatched dispute record")
    for out in systems.values():
        for k in seen:
            out.setdefault(k, current[k])
    return systems, dict(flags, max_drift=max(stats["drift"], default=0.0))


def summarize(rows, current, ctc, observations):
    systems, counts = outputs(rows, current, ctc, observations)
    comparisons = [("clipped_both", name, True) for name in systems]
    for row in measure(rows, systems, matrix_pair, comparisons):
        yield dict(**counts, **row)

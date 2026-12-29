"""Effects of relocating a row, replacing it and matching the first generated token."""

from __future__ import annotations

from collections import defaultdict
from statistics import fmean

from ..experiments.requested_line import ORDERS, ROLES
from .free_routes import foreign, paired_units
from .requested_line import classify
from .stop_probe import _estimate


def first(record):
    return record["ids"][0] if record["ids"] else None


def score_readings(reads, pair, donor):
    """For the conflict condition, a requested hit follows identity, a wrong hit follows place."""
    table = {}
    for role in ROLES:
        names = {k.split(".")[1] for k in reads if k.startswith(role + ".")}
        for name in sorted(names | {"full"}):
            r = reads[role + "." + name] if name != "full" else reads["full"]
            index = ROLES.index(role)
            aligned = reads[role + ".aligned"]
            other = reads[role + ".foreign_read"]
            a, b = pair[index]["gt"], pair[1 - index]["gt"]
            independent = first(other) is not None and first(other) not in {
                first(reads[p + ".isolated"]) for p in ROLES
            }
            scores = classify(r["pred"], a, b)
            table[role, name] = dict(
                **scores,
                choice=scores["requested"] - scores["wrong"],
                truncated=int(r["truncated"]),
                exact_aligned=int(r["ids"] == aligned["ids"]),
                first_aligned=int(first(r) is not None and first(r) == first(aligned)),
                first_isolated=int(
                    first(r) is not None and first(r) == first(reads[role + ".isolated"])
                ),
                foreign=int(foreign(r["pred"], pair, donor)),
                distinct_first=int(independent),
                foreign_first=int(independent and first(r) == first(other)),
            )
    for name in sorted({k[1] for k in table}):
        a, b = [table[role, name] for role in ROLES]
        table["both_directions", name] = dict(
            switch=a["requested"] * b["requested"],
            requested=(a["requested"] + b["requested"]) / 2,
            edits=(a["edits"] + b["edits"]) / 2,
        )
    return table


def summarize(records, pairs, model):
    if not records or len(records) != len(pairs) or len(pairs) % 2:
        raise ValueError("Need all donor pairs")
    observations = defaultdict(list)
    checks = defaultdict(list)
    for i, (record, pair) in enumerate(zip(records, pairs, strict=True)):
        donor = pairs[i ^ 1]
        if record["ids"] != [r["sample_id"] for r in (*pair, *donor)]:
            raise ValueError("Different order or donor")
        for order in ORDERS:
            trial = record["trials"][order]
            target = pair if order == "ab" else pair[::-1]
            for route, block in trial["routes"].items():
                reads = block["reads"]
                table = score_readings(reads, target, donor)
                observations[route].append(table)
                checks[route].append(
                    dict(
                        drift=block["first_drift"],
                        identity=trial["identity"],
                        duplicate=int(reads["full"]["ids"] != reads["duplicate"]["ids"]),
                        self_mismatch=sum(
                            int(not table[p, "self"]["exact_aligned"]) for p in ROLES
                        ),
                    )
                )
    for route, entries in observations.items():
        if len(entries) != len(pairs) * 2 or any(r.keys() != entries[0].keys() for r in entries):
            raise ValueError("Unpaired interventions")
        group = checks[route]
        metadata = dict(
            model=model,
            route=route,
            n=len(entries),
            groups=len(pairs) // 2,
            drift=max(s["drift"] for s in group),
            identity=max(s["identity"] for s in group),
            duplicate=sum(s["duplicate"] for s in group),
            self_mismatch=sum(s["self_mismatch"] for s in group),
        )

        def estimate(role, name, reference, metric):
            values = [
                r[role, name][metric] - (r[role, reference][metric] if reference else 0)
                for r in entries
            ]
            samples = paired_units(paired_units(values))
            if abs(fmean(samples) - fmean(values)) > 1e-8:
                raise ValueError("Incorrect pooling")
            return dict(
                **metadata,
                direction=role,
                method=name,
                reference=reference,
                metric=metric,
                **_estimate(samples),
            )

        for (role, name), sample in entries[0].items():
            for key in sample:
                yield estimate(role, name, "", key)
        for name, ref in (
            ("aligned", "foreign"),
            ("aligned", "first"),
            ("aligned", "first_three"),
            ("aligned", "isolated_first"),
            ("aligned", "moved"),
            ("late", "full"),
        ):
            for role in (*ROLES, "both_directions"):
                for key in (
                    "requested",
                    "edits",
                    "switch" if role == "both_directions" else "both",
                ):
                    yield estimate(role, name, ref, key)

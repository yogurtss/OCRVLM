"""Estimate crossed continuation effects using four original lines as one sampling unit."""

from __future__ import annotations

from collections import defaultdict
from statistics import fmean

from ..tracing.prefix_collision import SCENES, layout
from .requested_line import classify
from .stop_probe import _estimate

COMPARISONS = (
    ("full_one", "full"), ("full_two", "full_one"), ("aligned", "full"),
    ("aligned_one", "full_one"), ("matched_one", "full_one"),
    ("aligned_one", "matched_one"), ("matched", "foreign"),
)


def score(block, route, target, mate, other):
    reads = block["reads"]
    sources, rules = layout(route)
    if set(reads) != set(sources):
        raise ValueError("Incomplete reading layout")
    for key, (src, n) in rules.items():
        if reads[key]["ids"][:n] != reads[src]["ids"][:n]:
            raise ValueError("Unexpected copied tokens")
    base = reads["target"]["ids"]
    equal, unequal = reads["mate_top"]["ids"], reads["other_top"]["ids"]
    info = dict(
        realized=int(bool(base and equal and unequal and base[0] == equal[0] != unequal[0])),
        second=int(len(base) > 1 and len(equal) > 1 and base[1] != equal[1]),
        duplicate=int(base != reads["duplicate"]["ids"]),
        self_mismatch=sum(reads[s + ".full"]["ids"] != reads[s + ".self"]["ids"] for s in SCENES),
        drift=block["first_drift"],
    )
    out = {}
    for scene, competitor in zip(SCENES, (mate, other), strict=True):
        for name in sorted(k.split(".")[1] for k in sources if k.startswith(scene + ".")):
            r = reads[scene + "." + name]
            out[scene, name] = dict(
                **classify(r["pred"], target, competitor),
                tail=classify(r["tail"], target, competitor)["requested"],
                first_target=int(bool(base and base[:1] == r["ids"][:1])),
                exact_target=int(base == r["ids"]),
                truncated=int(r["truncated"]),
            )
    return info, out


def summarize(records, model):
    """Positive interaction = larger intervention effect when the two first tokens differ."""
    if not records or len(set(k for k, _, _ in records)) * 4 != len(records):
        raise ValueError("Need four targets per group")
    groups = defaultdict(list)
    for group, refs, record in records:
        groups[group].append(record)
    if any(len(v) != 4 for v in groups.values()):
        raise ValueError("Incomplete quadruplet")
    routes = set(records[0][2])
    if not routes or any(set(v) != routes for _, _, v in records):
        raise ValueError("Unbalanced routes")
    for route in sorted(routes):
        observed = [(g, *score(item[route], route, *refs)) for g, refs, item in records]
        for subset in ("all", "realized"):
            chosen = [(g, m, d) for g, m, d in observed if subset == "all" or m["realized"]]
            if not chosen:
                continue
            metadata = dict(
                model=model, route=route, subset=subset, n=len(chosen),
                groups=len({g for g, _, _ in chosen}),
                drift=max(m["drift"] for _, m, _ in chosen),
                **{k: sum(m[k] for _, m, _ in chosen)
                   for k in ("realized", "second", "duplicate", "self_mismatch")},
            )

            def estimate(scene, method, reference, metric):
                values = defaultdict(list)
                for g, _, d in chosen:
                    def delta(s):
                        old = d[s, reference][metric] if reference else 0
                        return d[s, method][metric] - old

                    change = delta("distinct") - delta("same") if scene == "interaction" else delta(scene)
                    values[g].append(change)
                units = [fmean(v) for v in values.values()]
                return dict(
                    **metadata, scene=scene, method=method, reference=reference, metric=metric,
                    count=sum(sum(v) for v in values.values()), **_estimate(units),
                )

            for (scene, method), metrics in chosen[0][2].items():
                for metric in metrics:
                    yield estimate(scene, method, "", metric)
            for method, reference in COMPARISONS:
                for metric in ("tail", "requested"):
                    for scene in (*SCENES, "interaction"):
                        yield estimate(scene, method, reference, metric)

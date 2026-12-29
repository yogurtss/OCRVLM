"""Score proposal coverage and compare local choices without changing the population."""

from __future__ import annotations

from collections import Counter, defaultdict

from ..interventions.nearby_ink import GUARDS, select
from .dataset_scores import line_counts, matrix_pair
from .evidence import measure


def summarize(rows, base, observations, *, legacy):
    keys = {r["sample_id"] for r in rows}
    if not keys or len(keys) != len(rows) or keys != base.keys() or keys != observations.keys():
        raise ValueError("Missing or repeated line observation")
    pool = defaultdict(dict)
    pool["baseline"] = base
    for k in sorted(keys):
        item = observations[k]
        decisions = select(base[k]["pred"], item, legacy=legacy)
        for name, text in decisions.items():
            pool[name][k] = dict(pred=text)

    # Reference comparisons begin only after each method has chosen its complete string.
    fields = (
        "skipped replayed drift branches proposals available local_skips "
        "candidate_lines better_sites worse_sites tied_sites potential_wins possible_rescues "
        "possible_savings cursor_fallback equal_box has_neighbor two_neighbors "
        "cover_fallback cursor_moves strict_one_han"
    ).split()
    info = Counter(dict.fromkeys(fields, 0))
    for row in rows:
        k, gt = row["sample_id"], row["gt"]
        before = base[k]["pred"]
        initial = line_counts(gt, before)[2]
        obs = observations[k]
        info["skipped"] += int(obs["skipped"])
        info["replayed"] += int(not obs["skipped"])
        info["drift"] += obs.get("drift", 0)
        info["branches"] += obs.get("searched", 0)
        options = obs["proposals"]
        info["proposals"] += len(options)
        if len({q["pred"] for q in options} | {before}) != len(options) + 1:
            raise ValueError("Repeated proposal")
        best = initial
        live = False
        for q in options:
            if "skipped" in q:
                info["local_skips"] += 1
                continue
            live = True
            info["available"] += 1
            info["cover_fallback"] += int(q["cover"] is None)
            info["cursor_fallback"] += int(q["locations"]["cursor"].get("fallback", False))
            if q["local"]["cursor"]["box"] == q["local"]["uniform"]["box"]:
                info["equal_box"] += 1
            else:
                info["cursor_moves"] += 1
            sides = len(q["adjacent"])
            info["has_neighbor"] += int(sides > 0)
            info["two_neighbors"] += int(sides == 2)
            if q["pred"] == pool["strict"][k]["pred"] and q["required"]:
                info["strict_one_han"] += 1
            err = line_counts(gt, q["pred"])[2]
            info["better_sites" if err < initial else "worse_sites" if err > initial
                 else "tied_sites"] += 1
            best = min(best, err)
        info["candidate_lines"] += int(live)
        info["possible_savings"] += initial - best
        info["potential_wins"] += int(best < initial)
        info["possible_rescues"] += int(initial > 0 and best == 0)
    pairs = [("baseline", k, True) for k in pool]
    pairs.extend([
        ("uniform_strict", "strict", True), ("uniform_no_render", "no_render", True),
        ("strict", "no_render", True), ("cover", "strict", True),
        *(("strict", name, True) for name in GUARDS),
    ])
    if legacy:
        pairs.extend([
            ("fixed_strict", "strict", True), ("fixed_strict", "fixed_no_render", True),
            ("uniform_strict", "fixed_strict", True),
        ])
    for record in measure(rows, pool, matrix_pair, pairs):
        yield dict(**info, **record)

"""Score fixed in-context candidates. Keep aggregate interventions separate from diagnostics."""

from __future__ import annotations

from collections import Counter, defaultdict

from ..interventions.inplace_glyph import METHODS, choose, decisions, evidence
from .dataset_scores import DATASETS, matrix_pair
from .evidence import measure
from .glyph_calibration import disposition


def evaluate(rows, base, probes, observations):
    ids = {r["sample_id"] for r in rows}
    if not ids or len(ids) != len(rows) or not all(x.keys() == ids for x in (base, probes, observations)):
        raise ValueError("Incomplete row set")
    systems = {"baseline": base, **{name: {} for name in METHODS}}
    for key in sorted(ids):
        outputs = choose(base[key]["pred"], probes[key]["candidates"], observations[key])
        for method, pred in outputs.items():
            systems[method][key] = dict(pred=pred)
    counters, diagnostics = defaultdict(Counter), defaultdict(Counter)
    shared = dict(
        candidates=0, evaluated=0, max_drift=0.0, max_common=0.0,
        mean_drift=0.0, sign_changes=0, checked_lines=0,
    )
    for r in rows:
        key = r["sample_id"]
        before, trials = base[key]["pred"], probes[key]["candidates"]
        active = False
        for p, obs in zip(trials, observations[key], strict=True):
            shared["candidates"] += 1
            if "skipped" in p:
                continue
            good, kind = disposition(before, r["gt"], p["index"], p["other"])
            for method, accepted in decisions(p, obs).items():
                if accepted:
                    counters[method][good] += 1
            if "skipped" in obs:
                continue
            active = True
            shared["evaluated"] += 1
            shared["max_drift"] = max(shared["max_drift"], obs["drift"])
            shared["mean_drift"] += obs["drift"]
            shared["max_common"] = max(shared["max_common"], obs["common"])
            shared["sign_changes"] += obs["step"][0] > 0
            for view in ("step", "path"):
                flags = evidence(obs[view])
                for stratum in ("all", kind):
                    item = diagnostics[DATASETS[r["source"]], stratum, view]
                    item.update(flags)
                    item.update(
                        total=1, also_erased=flags["direct"] and flags["missing"],
                        improved=good == "improved", worsened=good == "worsened",
                        both=flags["opposing"] and flags["located"],
                        ended=obs["eos"],
                    )
        shared["checked_lines"] += active
    shared["mean_drift"] /= max(1, shared["evaluated"])
    outcomes = []
    contrasts = [("baseline", name, True) for name in systems]
    contrasts += [(ref, "inplace", True) for ref in ("calibrated_shift", "path", "inplace_path")]
    for item in measure(rows, systems, matrix_pair, contrasts):
        c = counters[item["method"]]
        outcomes.append(dict(
            **shared, slot_accepted=sum(c.values()), slot_improved=c["improved"],
            slot_worsened=c["worsened"], slot_same=c["same"], **item,
        ))
    effects = [
        dict(dataset=ds, stratum=k, view=view, **v)
        for (ds, k, view), v in diagnostics.items()
    ]
    return outcomes, effects

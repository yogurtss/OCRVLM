"""Paired tests of changing a subset of visual sites versus both decoded endpoints."""

from .dataset_scores import matrix_pair
from .evidence import measure


def trace(record):
    return dict(pred=record["pred"], ids=record["token_ids"], truncated=record["at_limit"])


def summarize(rows, base, control, edits):
    keys = {r["sample_id"] for r in rows}
    if not keys or len(keys) != len(rows) or keys != base.keys() or keys != control.keys():
        raise ValueError("Incomplete baseline or grid control")
    active = {k for k, p in control.items() if p["masked_input"]}
    if active != edits.keys():
        raise ValueError("Missing or unexpected partial edit")
    systems = dict(baseline=base, grid_line=control)
    names = dict(original="original_replay", masked="masked_replay",
                 local="local_line", context="context_line")
    for key, name in names.items():
        systems[name] = {
            k: edits[k]["reads"][key] if k in active else trace(base[k]) for k in keys
        }
    drifts = dict(
        original_drift=sum(trace(base[k]) != systems["original_replay"][k] for k in active),
        masked_drift=sum(trace(control[k]) != systems["masked_replay"][k] for k in active),
        unchanged_drift=sum(trace(base[k]) != trace(control[k]) for k in keys - active),
    )
    comparisons = [("baseline", k, True) for k in systems] + [
        (k, "local_line", True) for k in ("grid_line", "masked_replay", "context_line")
    ]
    for group, ids in (("all", keys), ("masked", active)):
        if not ids:
            continue
        subset = [r for r in rows if r["sample_id"] in ids]
        for scores in measure(subset, systems, matrix_pair, comparisons):
            yield dict(subset=group, masks=len(active), **drifts, **scores)

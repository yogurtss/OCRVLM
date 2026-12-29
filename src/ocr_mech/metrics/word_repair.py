"""Paired exact and edit outcomes for changed spelling and ordinary word controls."""

from __future__ import annotations

from .behavior import distance
from .dataset_scores import paired_ci
from ..interventions.word_repair import choices


def differences(rows, outputs, ref, method):
    if not rows or len(rows) != len(outputs):
        raise ValueError("Expected a prediction for each word")
    before, after = [], []
    delta = []
    opposite = edits = changes = 0
    for r, item in zip(rows, outputs, strict=True):
        old, new = item[ref], item[method]
        gt = r["gt"]
        a, b = int(old == gt), int(new == gt)
        before.append((r["group_id"], a, 1))
        after.append((r["group_id"], b, 1))
        delta.append(b - a)
        edits += distance(gt, new)
        changes += old != new
        opposite += new == r["alternative"]
    n = len(rows)
    correct = sum(x[1] for x in after)
    chars = sum(len(r["gt"]) for r in rows)
    low, high = paired_ci(before, after)
    return dict(
        method=method,
        reference=ref,
        n=n,
        groups=len({x[0] for x in after}),
        chars=chars,
        exact=correct,
        accuracy=correct / n,
        delta=sum(delta) / n,
        low=low,
        high=high,
        rescued=delta.count(1),
        harmed=delta.count(-1),
        changes=changes,
        opposite=opposite,
        edits=edits,
        cer=edits / chars,
    )


def assess(rows, observations, previous=None, ctc=None):
    if not rows or len(observations) != len(rows):
        raise ValueError("Incomplete region results")
    if len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Repeated word")
    data = [choices(item) for item in observations]
    if previous is not None:
        for item, past in zip(data, previous, strict=True):
            for name in ("raw", "separated", "confirmed"):
                item["six_" + name] = past[name]
    if ctc is not None:
        for item, value in zip(data, ctc, strict=True):
            item["pp6"] = value
    kinds = {r["kind"] for r in rows}
    for kind in ["all", *sorted(kinds)] if len(kinds) > 1 else ["all"]:
        ids = [i for i, r in enumerate(rows) if kind == "all" or r["kind"] == kind]
        part = [rows[i] for i in ids]
        out = [data[i] for i in ids]
        for name in out[0]:
            result = differences(part, out, "raw", name)
            yield dict(kind=kind, **result)
            if name in {"separated", "case_vote", "case_gap", "pp6"}:
                yield dict(kind=kind, **differences(part, out, name, "confirmed"))
            if name.startswith("six_"):
                yield dict(kind=kind, **differences(part, out, name, name[4:]))

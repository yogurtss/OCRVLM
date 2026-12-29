"""Exact target matches, paired lexical accuracy and changes on ordinary words."""

from __future__ import annotations

from collections import defaultdict

from ..interventions.word_vote import decide
from .behavior import distance
from .dataset_scores import paired_ci


def summarize(rows, items):
    predictions = [decide(v) for v in items]
    if not rows or len(rows) != len(items):
        raise ValueError("Missing word")
    index = defaultdict(list)
    for i, r in enumerate(rows):
        index["all"].append(i)
        index[r["kind"]].append(i)
    matched = "changed" in index
    pairs = defaultdict(dict)
    if matched:
        for i, r in enumerate(rows):
            key = r["meta"]["pair"]
            if r["kind"] in pairs[key]:
                raise ValueError("Repeated pair")
            pairs[key][r["kind"]] = i
        if any(set(v) != {"changed", "regular"} for v in pairs.values()):
            raise ValueError("Unpaired rendering")
        for record in pairs.values():
            a, b = rows[record["changed"]], rows[record["regular"]]
            if (
                a["group_id"] != b["group_id"]
                or a["gt"] != b["alternative"]
                or b["gt"] != a["alternative"]
            ):
                raise ValueError("Labels or groups do not match")
    for kind, ids in index.items():
        if kind != "all" and len(ids) == len(rows):
            continue
        old = [int(predictions[i]["raw"] == rows[i]["gt"]) for i in ids]
        groups = [rows[i]["group_id"] for i in ids]
        for key in predictions[0]:
            text = [predictions[i][key] for i in ids]
            correct = [int(p == rows[i]["gt"]) for p, i in zip(text, ids, strict=True)]
            low, high = paired_ci(
                [(g, x, 1) for g, x in zip(groups, old, strict=True)],
                [(g, x, 1) for g, x in zip(groups, correct, strict=True)],
            )
            changes = [a - b for a, b in zip(correct, old, strict=True)]
            native = [predictions[i]["raw"] for i in ids]
            edits = sum(distance(p, rows[i]["gt"]) for p, i in zip(text, ids, strict=True))
            chars = sum(len(rows[i]["gt"]) for i in ids)
            yield dict(
                method=key,
                kind=kind,
                n=len(ids),
                groups=len(set(groups)),
                exact=sum(correct),
                accuracy=sum(correct) / len(ids),
                delta=sum(changes) / len(ids),
                low=low,
                high=high,
                rescued=changes.count(1),
                harmed=changes.count(-1),
                opposite=sum(p == rows[i]["alternative"] for p, i in zip(text, ids, strict=True)),
                changed=sum(x != y for x, y in zip(text, native, strict=True)),
                edits=edits,
                chars=chars,
                cer=edits / chars,
            )
    if matched:

        def both(key):
            return [
                (
                    rows[p["changed"]]["group_id"],
                    int(all(predictions[i][key] == rows[i]["gt"] for i in p.values())),
                    1,
                )
                for p in pairs.values()
            ]

        before = both("raw")
        for key in predictions[0]:
            now = both(key)
            low, high = paired_ci(before, now)
            hits = sum(v for g, v, n in now)
            delta = [y - x for (_, x, _), (_, y, _) in zip(before, now, strict=True)]
            yield dict(
                method=key,
                kind="pair",
                n=len(now),
                groups=len({g for g, v, n in now}),
                exact=hits,
                accuracy=hits / len(now),
                delta=sum(delta) / len(now),
                low=low,
                high=high,
                rescued=delta.count(1),
                harmed=delta.count(-1),
            )

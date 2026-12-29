"""Post-hoc spelling audit. Predictions and candidate word boxes must already be fixed."""

from __future__ import annotations

from collections import Counter
import re
import string

from ..interventions.word_consensus import revise
from ..interventions.word_views import one_edit
from .dataset_scores import paired_ci


def occurrences(text, word):
    """Require a whole ASCII token at alphabetic ends, preserving literal punctuation."""
    if not word:
        raise ValueError("Missing spelling")
    left = r"(?<![A-Za-z])" if word[0] in string.ascii_letters else ""
    right = r"(?![A-Za-z])" if word[-1] in string.ascii_letters else ""
    return [m.span(1) for m in re.finditer(left + "(?=(" + re.escape(word) + ")" + right + ")", text)]


def iou(a, b):
    def area(box):
        x, y, xx, yy = box
        if xx <= x or yy <= y:
            raise ValueError("Invalid word box")
        return (xx - x) * (yy - y)

    x = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    y = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return x * y / (area(a) + area(b) - x * y)


def centered(box, label):
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return label[0] <= x < label[2] and label[1] <= y < label[3]


def local_changes(original, prediction, proposals):
    """Only attribute outputs reconstructed exactly by accepted single-letter proposals."""
    if prediction == original:
        return []
    revise(original, proposals)  # Check ordering, disjointness and old words.
    if len(original) != len(prediction):
        return None
    active = [e for e in proposals if prediction[e["start"]:e["end"]] == e["new"]]
    if revise(original, active) != prediction:
        return None
    return [(e["start"] + one_edit(e["old"], e["new"]), e["box"]) for e in active]


def count(spans, raw, pred, edits):
    if not spans:
        raise ValueError("No targets supplied")
    changes = local_changes(raw, pred, edits)
    result = Counter(
        labels=len(spans), identical=0, official=0, distinct=0, distinct_substring=0,
        whole=0, both=0, only=0, prior_only=0, gained=0, lost=0,
        local_gains=0, position=0, iou_half=0, ambiguous=0,
        local_edits=len(changes or ()), outside=0, nonlocal_output=int(changes is None),
    )
    for _, box in changes or ():
        result["outside"] += not any(iou(box, s["bbox_crop"]) > 0 for s in spans)
    links = []
    for i, s in enumerate(spans):
        target, other = s["visible"], s["prior"]
        if not target or not other:
            raise ValueError("Incomplete spelling label")
        result["official"] += target in pred
        if target == other:
            result["identical"] += 1
            continue
        before, after = occurrences(raw, target), occurrences(pred, target)
        rival = bool(occurrences(pred, other))
        result.update(
            distinct=1, distinct_substring=target in pred, whole=bool(after),
            both=bool(after) and rival, only=bool(after) and not rival,
            prior_only=not after and rival, gained=bool(after) and not before,
            lost=not after and bool(before),
        )
        if before or not after or not changes:
            continue
        result["local_gains"] += 1
        for j, (pos, box) in enumerate(changes):
            if any(a <= pos < b for a, b in after) and centered(box, s["bbox_crop"]):
                links.append((i, j, iou(box, s["bbox_crop"])))
    a = Counter(i for i, _, _ in links)
    b = Counter(j for _, j, _ in links)
    for i, j, overlap in links:
        if a[i] == b[j] == 1:
            result["position"] += 1
            result["iou_half"] += overlap >= 0.5
    result["ambiguous"] = len(a) - result["position"]
    return result


def evaluate(rows, items):
    keys = {r["sample_id"] for r in rows}
    if len(keys) != len(rows) or not rows or not keys <= items.keys():
        raise ValueError("Missing or duplicate block")
    policies = list(items[rows[0]["sample_id"]]["texts"])
    totals = {m: Counter() for m in policies}
    groups = {m: [] for m in policies}
    for row in rows:
        item = items[row["sample_id"]]
        texts = item["texts"]
        if set(texts) != set(policies):
            raise ValueError("Missing policy")
        for method in policies:
            sample = count(row["spans"], texts["baseline"], texts[method], item["edits"])
            totals[method].update(sample)
            if sample["distinct"]:
                groups[method].append((row["group_id"], sample["whole"], sample["distinct"]))
    for method in policies:
        scores = totals[method]
        if totals["baseline"]["whole"] + scores["gained"] - scores["lost"] != scores["whole"]:
            raise ValueError("Paired gains do not sum")
        low, high = paired_ci(groups["baseline"], groups[method])
        yield dict(
            method=method, n=len(rows), groups=len({v[0] for v in groups[method]}),
            **scores, rate=scores["whole"] / scores["distinct"],
            gain=(scores["gained"] - scores["lost"]) / scores["distinct"], low=low, high=high,
        )

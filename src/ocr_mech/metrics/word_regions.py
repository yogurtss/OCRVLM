"""Word tests use complete regions. The known two strings are isolated from the method metrics."""

from __future__ import annotations

from collections import defaultdict
from statistics import fmean

from ..interventions.word_check import decisions
from ..interventions.word_views import options, proposals, one_edit
from .behavior import distance
from .dataset_scores import paired_ci


def resolve(item):
    """Reconstruct choices from unlabelled OCR proposals and their paired scores."""
    systems = dict(item["candidates"])
    base = systems["raw"]
    readings = item["readings"]
    systems["raw_trimmed"] = readings["raw"]["pred"].strip()
    for name in ("single_vote", "ctc_single"):
        x = systems[name]
        record = item["checks"].get(x, {})
        if record.get("annotated"):
            raise ValueError("No labelled boxes during inference")
        tests = decisions(record.get("scores", [0.0] * 4))
        for tag, take in tests.items():
            systems[name + "_" + tag] = x if take else base
    # A single model can test multiple candidates with no outside word reader.
    for key, pool in (
        ("native", ("single_vote", "parts", "reverse", "gap", "spaced", "padded")),
        ("hybrid", ("ctc_single", "single_vote", "parts", "reverse", "gap", "spaced", "padded")),
    ):
        for test in ("local", "localized", "weighted"):
            accepted = []
            for branch in pool:
                x = systems[branch]
                record = item["checks"].get(x, {})
                if record.get("annotated"):
                    raise ValueError("Label contamination")
                if "scores" not in record or not decisions(record["scores"])[test]:
                    continue
                a, b, c, _ = record["scores"]
                accepted.append((min(a, c) - b, x))
            systems[key + "_" + test] = max(accepted)[1] if accepted else base
    return systems


def reads(table, ctc):
    if ctc:
        return dict(options(proposals(table)), raw_trimmed=table["raw"]["pred"].strip())
    return resolve(table)


def rates(rows, systems, *, ctc=False):
    if len(rows) != len(systems) or not rows:
        raise ValueError("Missing words")
    values = [reads(t, ctc) for t in systems]
    groups = [r["group_id"] for r in rows]
    correct = [v["raw"] == r["gt"] for v, r in zip(values, rows, strict=True)]
    original = [distance(v["raw"], r["gt"]) for v, r in zip(values, rows, strict=True)]
    refs = [(g, int(c), 1) for g, c in zip(groups, correct, strict=True)]
    n = len(rows)
    chars = sum(len(r["gt"]) for r in rows)
    for name in values[0]:
        predictions = [v[name] for v in values]
        edits = [distance(text, r["gt"]) for text, r in zip(predictions, rows, strict=True)]
        outcomes = [e == 0 for e in edits]
        before = sum(correct)
        hits = sum(outcomes)
        opposite = sum(text == r["alternative"] for text, r in zip(predictions, rows, strict=True))
        now = [(g, int(b), 1) for g, b in zip(groups, outcomes, strict=True)]
        low, high = paired_ci(refs, now)
        yield dict(
            method=name,
            n=n,
            groups=len(set(groups)),
            chars=chars,
            exact=hits,
            accuracy=hits / n,
            alternative=opposite,
            other=n - hits - opposite,
            delta=(hits - before) / n,
            low=low,
            high=high,
            changed=sum(x != v["raw"] for x, v in zip(predictions, values, strict=True)),
            wins=sum(a > b for a, b in zip(original, edits, strict=True)),
            losses=sum(a < b for a, b in zip(original, edits, strict=True)),
            rescued=sum(not x and y for x, y in zip(correct, outcomes, strict=True)),
            harmed=sum(x and not y for x, y in zip(correct, outcomes, strict=True)),
            edits=sum(edits),
            cer=sum(edits) / chars,
        )


def explain(rows, items):
    """Score the annotated alternative pair separately from all unlabelled transcriptions."""
    if len(rows) != len(items):
        raise ValueError("Missing explanations")
    paired = rows[0]["kind"] in ("changed", "regular")
    for mode in ("estimated", "exact") if paired else ("estimated",):
        buckets = defaultdict(dict)
        for row, rec in zip(rows, items, strict=True):
            if one_edit(row["gt"], row["alternative"]) is None:
                if rec:
                    raise ValueError("Unexpected multi-letter score")
                continue
            if mode not in rec:
                raise ValueError("Missing condition")
            info = rec[mode]
            if "scores" not in info:
                continue
            if info["annotated"] != (mode == "exact"):
                raise ValueError("Different region type")
            k = row["meta"]["pair"] if paired else row["sample_id"]
            if row["kind"] in buckets[k]:
                raise ValueError("Repeated word condition")
            buckets[k][row["kind"]] = (row, info)
        required = ("changed", "regular") if paired else ("corrupted",)
        selected = [v for v in buckets.values() if set(v) == set(required)]
        if not selected:
            raise ValueError("No scored words")
        for field in ("scores", "first"):
            values = defaultdict(list)
            for v in selected:
                g = v[required[0]][0]["group_id"]
                odds = [v[name][1][field] for name in required]
                if paired:
                    if v["changed"][0]["alternative"] != v["regular"][0]["gt"]:
                        raise ValueError("Incompatible synthetic pair")
                    if v["changed"][0]["group_id"] != v["regular"][0]["group_id"]:
                        raise ValueError("Unpaired grouping")
                for key, s in zip(required, odds, strict=True):
                    raw, hidden, far, empty = s
                    for test, t in dict(
                        raw=raw,
                        hidden=hidden,
                        far=far,
                        blank=empty,
                        raw_minus_hidden=raw - hidden,
                        far_minus_hidden=far - hidden,
                        changed_preferred=int(raw > 0),
                        local_preferred=int(raw - hidden > 0),
                        remote_preferred=int(raw - far > 0),
                    ).items():
                        values[key, test].append((g, t, 1))
                if paired:
                    a, b = odds
                    for test, t in dict(
                        response=a[0] - b[0],
                        hidden_response=a[1] - b[1],
                        far_response=a[2] - b[2],
                        nonvisual=(a[0] + b[0]) / 2,
                        paired_correct=int(a[0] > 0 > b[0]),
                        local_correct=int(a[0] - a[1] > 0 > b[0] - b[1]),
                        remote_correct=int(a[0] - a[2] > 0 > b[0] - b[2]),
                    ).items():
                        values["pair", test].append((g, t, 1))
            for (kind, test), samples in values.items():
                low, high = paired_ci([(g, 0, 1) for g, v, _ in samples], samples)
                yield dict(
                    mode=mode,
                    score=field,
                    kind=kind,
                    test=test,
                    total=len(rows) // len(required),
                    n=len(samples),
                    groups=len({g for g, _, _ in samples}),
                    mean=fmean(v for _, v, _ in samples),
                    low=low,
                    high=high,
                    positive=sum(v > 0 for _, v, _ in samples),
                    max_shared=max(x[1]["common"] for d in selected for x in d.values()),
                )

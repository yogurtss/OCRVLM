"""Paired character errors and direction-specific overlap on region crops."""

from __future__ import annotations

from collections import defaultdict
import unicodedata

import numpy as np

from ..data.form_margins import CONDITIONS
from .behavior import distance


def normalize(text):
    return " ".join(text.split())


def grams(text):
    seq = "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())
    return {seq[i : i + 4] for i in range(len(seq) - 3)}


def markers(row):
    """Only use complete within-word n-grams. Drop ambiguous target and opposite hits."""
    truth = grams(row["gt"])
    hits = {}
    for side, entries in row["meta"]["support"].items():
        hits[side] = (
            set().union(*(grams(w["text"]) for w in entries if w["coverage"] >= 0.5)) - truth
        )
    return dict(top=hits["top"] - hits["bottom"], bottom=hits["bottom"] - hits["top"])


def pair_rows(lines, controls, outputs):
    result = defaultdict(dict)
    index = {r["meta"]["field"]: r for r in lines}
    if not index or len(lines) != len(index) or any(r["tier"] != "wide" for r in lines):
        raise ValueError("Need unique wide fields")
    for row in controls:
        cond = row["tier"]
        line = index[row["meta"]["field"]]
        sid = line["sample_id"]
        if any(line[k] != row[k] for k in ("gt", "group_id", "stratum", "meta")):
            raise ValueError("Different field in control")
        if cond not in CONDITIONS[1:] or sid in result[cond]:
            raise ValueError("Duplicate condition or unexpected crop")
        result[cond][sid] = outputs[row["sample_id"]]
    keys = {r["sample_id"] for r in lines}
    if set(result) != set(CONDITIONS[1:]) or any(k.keys() != keys for k in result.values()):
        raise ValueError("Missing paired controls")
    return dict(result)


def page_counts(rows, draws=10000, seed=20261226):
    groups = sorted({r["group_id"] for r in rows})
    rng = np.random.default_rng(seed)
    probs = np.full(len(groups), 1 / len(groups))
    samples = rng.multinomial(len(groups), probs, size=draws)
    return {g: i for i, g in enumerate(groups)}, samples


def evaluate(rows, outputs):
    """Joint page resamples for every comparison, keeping original micro denominators."""
    page, samples = page_counts(rows)
    ids = [r["sample_id"] for r in rows]
    gt = [normalize(r["gt"]) for r in rows]
    signatures = [markers(r) for r in rows]
    words = sum(len(g.split()) for g in gt)
    chars = sum(map(len, gt))
    denom = np.zeros(len(page), dtype=int)
    groups = [page[r["group_id"]] for r in rows]
    np.add.at(denom, groups, list(map(len, gt)))
    denom_draw = samples @ denom
    baseline = [normalize(outputs["baseline"][k]["pred"]) for k in ids]
    before = np.array([distance(g, b) for g, b in zip(gt, baseline, strict=True)])
    for method, records in outputs.items():
        preds = [normalize(records[k]["pred"]) for k in ids]
        errs = np.array([distance(g, p) for g, p in zip(gt, preds, strict=True)])
        word_err = sum(distance(g.split(), p.split()) for g, p in zip(gt, preds, strict=True))
        diff = np.zeros(len(page), dtype=int)
        np.add.at(diff, groups, errs - before)
        lower, upper = np.quantile((samples @ diff) / denom_draw, [0.025, 0.975])
        overlaps = {}
        for side in ("top", "bottom"):
            overlaps[side + "_eligible"] = sum(bool(m[side]) for m in signatures)
            overlaps[side + "_matched"] = sum(
                bool(m[side] & grams(p)) for m, p in zip(signatures, preds, strict=True)
            )
        yield dict(
            method=method,
            n=len(rows),
            pages=len(page),
            chars=chars,
            edits=int(errs.sum()),
            cer=errs.sum() / chars,
            delta=diff.sum() / chars,
            ci_low=lower,
            ci_high=upper,
            words=words,
            word_edits=word_err,
            wer=word_err / words,
            exact=int(np.sum(errs == 0)),
            wins=int(np.sum(errs < before)),
            losses=int(np.sum(errs > before)),
            rescued=int(np.sum((errs == 0) & (before != 0))),
            harmed=int(np.sum((errs != 0) & (before == 0))),
            changed=sum(p != b for p, b in zip(preds, baseline, strict=True)),
            **overlaps,
        )

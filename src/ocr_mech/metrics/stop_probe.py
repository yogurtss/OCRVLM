"""Paired image-level estimates, including refusals, prefix drift and intact lines."""

from __future__ import annotations

import numpy as np

from ..data.edge_pairs import LEVELS
from ..interventions.line_scope import letters
from .behavior import distance


def extra_match(pred, target, donor, size=4):
    """Count an image once if a donor-only n-gram appears anywhere."""

    def grams(s):
        key = letters(s)
        return {key[i : i + size] for i in range(len(key) - size + 1)}

    return bool((grams(donor) - grams(target)) & grams(pred))


def _estimate(values, draws=10000):
    values = np.array(values, float)
    rng = np.random.default_rng(20261227)
    sampled = values[rng.integers(len(values), size=(draws, len(values)))].mean(1)
    lo, hi = np.quantile(sampled, [0.025, 0.975])
    return dict(
        mean=float(values.mean()), low=float(lo), high=float(hi), positive=int((values > 0).sum())
    )


def summarize(records, pairs, model):
    if not records or len(records) != len(pairs):
        raise ValueError("Incomplete stopping experiment")
    for record, (target, donor) in zip(records, pairs, strict=True):
        if (record["target"], record["donor"]) != (target["sample_id"], donor["sample_id"]):
            raise ValueError("Mismatched pair")
    for name in LEVELS:
        trials = [r["trials"][name] for r in records]
        values = [t["stop_log_odds"] for t in trials]
        baseline = [r["trials"]["clean"]["stop_log_odds"] for r in records]
        row = dict(
            model=model,
            test=name,
            n=len(values),
            log_odds=float(np.mean(values)),
            matching_history=sum(t["matches_history"] for t in trials),
            truncated=sum(t["truncated"] for t in trials),
            changed=sum(t["scope"] != t["pred"] for t in trials),
            **_estimate(np.subtract(values, baseline)),
        )
        if all("direct_mask" in t for t in trials):
            from ..interventions.isolated_line import shorter

            trials = [
                dict(
                    t,
                    isolated_line=t["direct_mask"]
                    if not t["truncated"] and shorter(t["pred"], t["direct_mask"])
                    else t["pred"],
                )
                for t in trials
            ]
        fields = ["pred", "scope"]
        for key in ("guarded", "edge_window", "edge_replay", "direct_mask", "aligned_mask", "isolated_line"):
            if any(key in t for t in trials):
                if not all(key in t for t in trials):
                    raise ValueError(f"Incomplete control {key}")
                fields.append(key)
        for field in fields:
            row[field + "_changed"] = sum(t[field] != t["pred"] for t in trials)
            errs = []
            copies = 0
            for trial, (a, b) in zip(trials, pairs, strict=True):
                pred = trial[field]
                copies += int(extra_match(pred, a["gt"], b["gt"]))
                gt = a["gt"] + (b["gt"] if name == "full" else "")
                errs.append(distance(letters(gt), letters(pred)))
            row[field + "_donor_hits"] = copies
            row[field + "_content_edits"] = sum(errs)
        yield row
    for contrast in (
        "restore_bottom",
        "restore_top",
        "inject_bottom",
        "inject_top",
        "restore_difference",
        "inject_difference",
        "restore_matched_difference",
        "inject_matched_difference",
        "mirror_difference",
    ):
        changes = []
        for rec in records:
            trials, p = rec["trials"], rec["patches"]
            clean = trials["clean"]["stop_log_odds"]
            partial = trials["three_quarters"]["stop_log_odds"]
            if contrast == "mirror_difference":
                delta = partial - trials["mirror"]["stop_log_odds"]
            elif contrast.endswith("difference"):
                kind = contrast.removesuffix("_difference")
                delta = p[kind + "_bottom"] - p[kind + "_top"]
            else:
                delta = p[contrast] - (clean if contrast.startswith("inject") else partial)
            changes.append(delta)
        yield dict(model=model, test=contrast, n=len(changes), **_estimate(changes))

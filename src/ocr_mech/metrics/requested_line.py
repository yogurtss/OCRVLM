"""Pair-level uncertainty for single-token, reversible instruction contrasts."""

from statistics import fmean

from ..experiments.requested_line import ORDERS, PROMPTS
from ..interventions.line_scope import letters
from .behavior import distance
from .stop_probe import _estimate, extra_match


def classify(pred, target, other):
    a = extra_match(pred, other, target)
    b = extra_match(pred, target, other)
    return dict(
        requested=int(a and not b),
        wrong=int(b and not a),
        both=int(a and b),
        neither=int(not a and not b),
        edits=distance(letters(pred), letters(target)),
    )


def summarize(rows, pairs, model):
    if not rows or len(rows) != len(pairs):
        raise ValueError("Incomplete instruction study")
    for r, (a, b) in zip(rows, pairs, strict=True):
        if (r["a"], r["b"]) != (a["sample_id"], b["sample_id"]):
            raise ValueError("Wrong instruction pair")
    for lang in ("native", *PROMPTS):
        by_scene = {}
        for view in ("full", "isolated"):
            measurements = []
            for record, (a, b) in zip(rows, pairs, strict=True):
                obs = []
                same, success, odds, onset = [], [], [], []
                for order in ORDERS:
                    pair = (a, b) if order == "ab" else (b, a)
                    data = record["trials"][order][lang]
                    top, bot = data[view]
                    same.append(top["pred"] == bot["pred"])
                    for j, item in enumerate((top, bot)):
                        scores = classify(item["pred"], pair[j]["gt"], pair[1 - j]["gt"])
                        obs.append(dict(scores, truncated=int(item["truncated"])))
                    success.append(bool(obs[-2]["requested"] and obs[-1]["requested"]))
                    if lang != "native" and view == "full":
                        for j, (u, v) in enumerate(data["odds"]):
                            odds.append(u - v if j == 0 else v - u)
                        onset.extend(data["start_matches"])
                sample = {k: fmean(trial[k] for trial in obs) for k in obs[0]}
                sample.update(same=fmean(same), switch=fmean(success))
                if odds:
                    sample.update(onset=fmean(onset), odds=fmean(odds))
                measurements.append(sample)
            by_scene[view] = measurements
        by_scene["isolated_minus_full"] = [
            {k: c[k] - a[k] for k in c}
            for a, c in zip(by_scene["full"], by_scene["isolated"], strict=True)
        ]
        for part, values in by_scene.items():
            for field in values[0]:
                yield dict(
                    model=model,
                    prompt=lang,
                    scene=part,
                    metric=field,
                    n=len(rows),
                    equal_start=sum(int(r["equal_start"]) for r in rows),
                    **_estimate([r[field] for r in values]),
                )

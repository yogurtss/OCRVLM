"""Paired line selection under native region requests and one-token instructions."""

from statistics import fmean

from ..experiments.requested_line import ORDERS, PROMPTS
from .requested_line import classify
from .stop_probe import _estimate


def views(request, native):
    for lang in ("native", *PROMPTS):
        for view in ("full", "isolated"):
            yield lang + "_" + view, request[lang][view]
    for key in ("pred", "nearest"):
        yield (
            "region" if key == "pred" else "nearest",
            [dict(native[r], pred=native[r][key]) for r in ("top", "bottom")],
        )


def summarize(pairs, instructions, regions, model):
    if not pairs:
        raise ValueError("No pairs")
    samples = []
    for pair, direct, boxes in zip(pairs, instructions, regions, strict=True):
        ids = [r["sample_id"] for r in pair]
        if [direct["a"], direct["b"]] != ids or boxes["ids"] != ids:
            raise ValueError("Mismatched registration")
        sums = {}
        for order in ORDERS:
            target = pair if order == "ab" else pair[::-1]
            for name, records in views(direct["trials"][order], boxes["trials"][order]):
                scores = []
                for i, item in enumerate(records):
                    scores.append(
                        dict(
                            **classify(item["pred"], target[i]["gt"], target[1 - i]["gt"]),
                            empty=int(not item["pred"]),
                            truncated=int(item["truncated"]),
                        )
                    )
                combined = {k: fmean(row[k] for row in scores) for k in scores[0]}
                combined.update(
                    top=scores[0]["requested"],
                    bottom=scores[1]["requested"],
                    switch=scores[0]["requested"] * scores[1]["requested"],
                    same=int(records[0]["pred"] == records[1]["pred"]),
                )
                sums.setdefault(name, []).append(combined)
        samples.append(
            {
                name: {key: fmean(r[key] for r in data) for key in data[0]}
                for name, data in sums.items()
            }
        )
    for name in samples[0]:
        if model == "ovis" and name == "nearest":
            continue
        for metric in samples[0][name]:
            for comparison in ("", "region"):
                if comparison and (
                    name == "region" or metric not in {"requested", "switch", "edits"}
                ):
                    continue
                scores = [
                    d[name][metric] - (d[comparison][metric] if comparison else 0) for d in samples
                ]
                yield dict(
                    model=model,
                    n=len(pairs),
                    method=name,
                    reference=comparison,
                    metric=metric,
                    **_estimate(scores),
                )

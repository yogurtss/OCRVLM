"""Paired separator effects for natural cells and typed Han redraws."""

import re

from ..data.rule_layout import CONDITIONS
from .behavior import distance
from .stop_probe import _estimate


def score(item, reference=None):
    if item["order"] != list(CONDITIONS) or set(item["free"]) != set(CONDITIONS):
        raise ValueError("Missing layout condition")
    scores = {}
    for i, name in enumerate(CONDITIONS):
        raw = item["free"][name]
        text = raw["pred"]
        count = len(re.findall("[|｜]", text))
        han = "".join(re.findall("[一-鿿]", text))
        out = dict(
            any_mark=int(count > 0),
            serial=int(count >= 4 and len(han) >= 6),
            marks=count, han=len(han), capped=int(raw["truncated"]),
        )
        if reference is not None:
            out.update(
                edits=distance(text, reference),
                han_edits=distance(han, reference),
                stripped_edits=distance(re.sub("[|｜]", "", text), reference),
                **{k: values[i] for k, values in item["odds"].items()},
            )
            out["amplification"] = out["bars"] - out["dots"]
        scores[name] = out
    return dict(
        scores=scores,
        repeat=int(item["free"]["vertical"]["ids"] != item["free"]["repeat"]["ids"]),
        shared=item.get("shared_max"),
        length=item.get("length_max"),
    )


def summarize(rows):
    if not rows:
        raise ValueError("Need complete document pairs")
    props = dict(n=len(rows), repeat=sum(r["repeat"] for r in rows))
    if rows[0]["shared"] is not None:
        props.update(
            shared_max=max(r["shared"] for r in rows),
            length_max=max(r["length"] for r in rows),
        )
    contrasts = {
        "add_vertical": {"vertical": 1, "plain": -1},
        "close_cells": {"full": 1, "vertical": -1},
        "v_by_h": {"full": 1, "vertical": -1, "horizontal": -1, "plain": 1},
        "continuity": {"vertical": 1, "broken": -1},
        "continuity_closed": {"full": 1, "broken_full": -1},
    }
    for metric in rows[0]["scores"]["plain"]:
        for name in CONDITIONS[:-1]:
            vals = [r["scores"][name][metric] for r in rows]
            yield dict(**props, name=name, metric=metric, total=sum(vals), **_estimate(vals))
        for name, weights in contrasts.items():
            vals = [
                sum(w * r["scores"][k][metric] for k, w in weights.items()) for r in rows
            ]
            yield dict(**props, name=name, metric=metric, total=sum(vals), **_estimate(vals))

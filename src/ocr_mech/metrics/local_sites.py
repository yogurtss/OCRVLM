"""Within-source trajectory effects and actual changes in freely decoded text."""

from __future__ import annotations

from statistics import fmean

from .stop_probe import _estimate


CONDITIONS = ("original", "swapped", "duplicate", "whole", "local", "context")


def free_effects(reads, matches, previous, earlier):
    if set(reads) != set(CONDITIONS):
        raise ValueError("Expected two complete endpoints, two checks, and both hybrids")
    result = {}

    def orientation(item):
        return item["own"] - item["alien"]

    for name in CONDITIONS:
        m = matches[name]
        for key in ("own", "alien", "target", "edits", "truncated", "alien_both", "own_both"):
            result[name, key] = m[key]
        result[name, "transfer"] = (orientation(matches["original"]) - orientation(m)) / 2
        if name in previous:
            result[name, "changed_ids"] = int(previous[name]["ids"] != reads[name]["ids"])
            result[name, "both_alien"] = m["alien"] * earlier[name]["alien"]
            result[name, "was_alien"] = earlier[name]["alien"]
            result[name, "was_own"] = earlier[name]["own"]
    for label in ("transfer", "own", "alien", "target", "edits"):
        result["local_minus_context", label] = result["local", label] - result["context", label]
    return result


def token_effects(paths, label, inner):
    if set(paths) != {"own", "alien"} or label not in ("logp", "correct"):
        raise ValueError("Missing source or unknown metric")
    if any("excluded" in p for p in paths.values()):
        return None
    own, alien = (paths[k]["scores"] for k in ("own", "alien"))
    if own.keys() != alien.keys():
        raise ValueError("The two sources must have the same conditions")

    def value(source, name):
        data = paths[source]
        vals = data["scores"][name][label]
        if len(vals) < 6 or len(vals) != data["size"]:
            raise ValueError("Invalid token history")
        return fmean(vals[1:-1] if inner else vals)

    orientation = {k: (value("alien", k) - value("own", k)) / 2 for k in own}
    effects = {k: v - orientation["original"] for k, v in orientation.items()}
    difference = effects["local"] - effects["context"]
    effects.update(
        local_minus_context=difference,
        local_contribution=(effects["swapped"] + difference) / 2,
        context_contribution=(effects["swapped"] - difference) / 2,
        equal_difference=effects["equal_local"] - effects["equal_context"],
        local_minus_roll=effects["local"] - (effects["forward"] + effects["backward"]) / 2,
    )
    return effects


def summarize(pairs):
    if not pairs or any(len(pair) != 2 for pair in pairs):
        raise ValueError("Both directions are needed for every image pair")
    flat = [r for pair in pairs for r in pair]
    keep = [pair for pair in pairs if all(
        "excluded" not in source for r in pair for source in r["paths"].values()
    )]
    error = 0.0
    for pair in keep:
        for r in pair:
            for src in r["paths"].values():
                p = src["scores"]
                error = max(error, max(
                    abs(a - b) for a, b in zip(p["original"]["logp"], p["duplicate"]["logp"], strict=True)
                ))
    metadata = dict(
        pairs=len(pairs), scored_pairs=len(keep),
        self_drift=sum(r["reads"]["original"] != r["reads"]["duplicate"] for r in flat),
        endpoint_drift=sum(r["reads"]["swapped"] != r["reads"]["whole"] for r in flat),
        zero=sum(r["geometry"]["zero"] for r in flat),
        max_error=max(r["dose_error"] for r in flat), max_logp_drift=error if keep else "",
    )
    for condition, metric in flat[0]["effects"]:
        key = condition, metric
        values = [fmean(x["effects"][key] for x in pair) for pair in pairs]
        yield dict(
            **metadata, history="free", condition=condition, metric=metric,
            total=sum(r["effects"][key] for r in flat), **_estimate(values),
        )
    if not keep:
        return
    for metric in ("logp", "correct"):
        for history in ("all", "inner"):
            values = [
                [token_effects(x["paths"], metric, history == "inner") for x in pair] for pair in keep
            ]
            for k in values[0][0]:
                means = [fmean(x[k] for x in pair) for pair in values]
                yield dict(
                    **metadata, history=history, condition=k, metric=metric, total="", **_estimate(means)
                )

"""Measure donor-specific text transfer from complementary sets of projected locations."""

from __future__ import annotations

from statistics import fmean, median

from .stop_probe import _estimate


READS = (
    "original", "duplicate", "swapped", "local", "context", "forward", "backward",
    "equal_local", "equal_context", "blank", "blank_local", "blank_context",
)


def measures(items):
    if set(items) != set(READS):
        raise ValueError("Missing or extra support intervention")

    def identity(k):
        return items[k]["own"] - items[k]["alien"]

    movement = {k: (identity("original") - identity(k)) / 2 for k in READS}
    location = movement["local"] - movement["context"]
    contrast = dict(
        local_minus_context=location,
        local_contribution=(movement["swapped"] + location) / 2,
        context_contribution=(movement["swapped"] - location) / 2,
        local_minus_swapped=movement["local"] - movement["swapped"],
        local_minus_roll=movement["local"] - (movement["forward"] + movement["backward"]) / 2,
        equal_difference=movement["equal_local"] - movement["equal_context"],
        new_local_minus_context=items["local"]["alien"] - items["context"]["alien"],
        old_context_minus_local=items["context"]["own"] - items["local"]["own"],
        erase_local_minus_context=items["blank_context"]["own"] - items["blank_local"]["own"],
        erase_local_minus_blank=items["blank"]["own"] - items["blank_local"]["own"],
    )
    return movement, contrast


def record(saved, items, old):
    reads, swap, erase = saved["reads"], saved["swap"], saved["erase"]
    if set(reads) != set(READS):
        raise ValueError("Incomplete pixel-support decoding")
    if not all(
        x["sites"] == saved["grid"][0] * saved["grid"][1] and 0 <= x["changed"] <= x["sites"]
        for x in (swap, erase)
    ):
        raise ValueError("Invalid intervention support")
    keep = {name: items[name] for name in reads}
    movement, contrasts = measures(keep)
    outcomes = {}
    for name, value in keep.items():
        results = {key: value[key] for key in ("target", "own", "alien", "truncated", "edits")}
        outcomes[name] = dict(
            **results, transfer=movement[name],
            same_as_original=int(reads[name]["ids"] == reads["original"]["ids"]),
            same_as_swapped=int(reads[name]["ids"] == reads["swapped"]["ids"]),
        )
    outcomes["contrast"] = contrasts
    checks = {
        "duplicate": reads["original"] != reads["duplicate"],
        **{k + "_drift": reads[k] != old[k] for k in ("original", "swapped", "blank")},
        "zero_budget": swap["zero"],
    }
    return dict(
        outcomes=outcomes, checks=checks, identity=saved["identity"], ratios=swap["ratios"],
        changed=swap["changed"] / swap["sites"], erased=erase["changed"] / erase["sites"],
        changed_norm=swap["local_norm"], other_norm=swap["context_norm"],
    )


def summarize(pairs):
    if not pairs or any(len(pair) != 2 for pair in pairs):
        raise ValueError("Pair the two directions for every source group")
    flat = [r for pair in pairs for r in pair]
    ratios = [x for r in flat for x in r["ratios"]]
    head = dict(
        pairs=len(pairs), n=len(flat), identity_max=max(r["identity"] for r in flat),
        norm_min=min(ratios, default=""), norm_max=max(ratios, default=""),
        fraction=fmean(r["changed"] for r in flat),
        fraction_min=min(r["changed"] for r in flat),
        fraction_max=max(r["changed"] for r in flat),
        erased_fraction=fmean(r["erased"] for r in flat),
        local_norm=median(r["changed_norm"] for r in flat),
        context_norm=median(r["other_norm"] for r in flat),
        **{k: sum(r["checks"][k] for r in flat) for k in flat[0]["checks"]},
    )
    for name, values in flat[0]["outcomes"].items():
        for key in values:
            groups = [fmean(r["outcomes"][name][key] for r in pair) for pair in pairs]
            total = sum(r["outcomes"][name][key] for r in flat)
            yield dict(**head, condition=name, metric=key, total=total, **_estimate(groups))

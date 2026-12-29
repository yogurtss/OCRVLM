"""Counterfactual decisions on two complete frozen reads, with direct verification."""

from __future__ import annotations

from collections import defaultdict

from PIL import Image

from ..data.single_reader import pixel_hash
from ..interventions.cell_grid import detect, fences, regular
from ..interventions.line_prefilter import prepare_line


def checks(image, filtered):
    _, info = prepare_line(image)
    if info["masked_input"] != filtered["masked_input"]:
        raise ValueError("Cached and recomputed geometry disagree")
    if not info["masked_input"]:
        return dict(grid=False, spanning=False, periodic=False, two_weak=False, either_rule=False)
    top, bottom = info["top_rule"], info["bottom_rule"]
    return dict(
        grid=detect(image),
        spanning=detect(image, min_span=0.5),
        periodic=regular(fences(image)),
        two_weak=min(top, bottom) >= 0.3,
        either_rule=max(top, bottom) >= 0.6,
    )


def replay(bench, rows, systems):
    """When a direct generation exists, discrepancy counts never replace its text."""
    results = defaultdict(dict)
    rejected = defaultdict(int)
    drift = defaultdict(int)
    unmasked = defaultdict(int)
    attempted = 0
    for row in rows:
        key = row["sample_id"]
        filtered = systems["line_prefilter"][key]
        attempted += filtered["masked_input"]
        with Image.open(bench / row["image"]) as f:
            if pixel_hash(f) != row["pixel_sha256"]:
                raise ValueError("Different original image")
            flags = checks(f.convert("RGB"), filtered)
        for suffix, primary, fallback in (
            ("line", "line_prefilter", "baseline"),
            ("fields", "filtered_fields", "checked_fields"),
        ):
            masked = systems[primary][key]
            if masked["masked_input"] != filtered["masked_input"]:
                raise ValueError("Field and region readers saw different masks")
            original = systems[fallback][key]
            if not filtered["masked_input"]:
                unmasked[suffix] += original["pred"] != masked["pred"]
            for rule, veto in flags.items():
                name = rule + "_" + suffix
                proposed = original if veto else masked
                rejected[name] += veto
                if name in systems:
                    direct = systems[name][key]
                    if direct["masked_input"] != (filtered["masked_input"] and not veto):
                        raise ValueError(f"Direct grid decision disagrees at {key}")
                    drift[name] += direct["pred"] != proposed["pred"]
                    proposed = direct
                results[name][key] = proposed
    notes = {
        k: dict(
            masked_before=attempted,
            grid_veto=rejected[k],
            unmasked_differences=unmasked[k.rsplit("_", 1)[1]],
            direct_differences=drift.get(k, 0) if k in systems else None,
            direct=int(k in systems),
        )
        for k in results
    }
    return dict(results), notes

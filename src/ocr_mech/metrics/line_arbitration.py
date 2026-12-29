"""Replay refusal on lined paper and isolate compatibility-equivalent edits."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from PIL import Image

from ..data.single_reader import pixel_hash
from ..interventions.border_ink import border_ratio
from ..interventions.line_scope import Band
from ..interventions.ruled_paper import compatibility_change, rule_support
from .border_ink import replay


def choose(image, before, proposal, clipped, combined, trace):
    """Apply the same refusal to the single and hybrid variants, never to separate field edits."""
    old = before["pred"]
    one, both = clipped, combined
    alt = trace.get("masked", old)
    if clipped["pred"] != old:
        if proposal["pred"] != clipped["pred"] or combined["pred"] != clipped["pred"]:
            raise ValueError("Inconsistent range edits")
        if min(rule_support(image)) >= 0.6:
            one = both = before
    adjusted = one
    if proposal["pred"] == old and not before["at_limit"] and compatibility_change(old, alt):
        ratio, _ = border_ratio(image, Band(**trace["band"]))
        if ratio >= 0.25 and min(rule_support(image)) < 0.6:
            adjusted = dict(pred=alt)
    return one, both, adjusted


def arbitrate(bench, rows, systems, methods):
    center = methods["center_audit"]
    clips = replay(bench, rows, systems, center, methods["window_audit"])
    result = defaultdict(dict, clips)
    for r in rows:
        k = r["sample_id"]
        before, proposal = systems["baseline"][k], systems["center_isolated"][k]
        single, both = clips["clipped_line"][k], clips["clipped_both"][k]
        alt = center[k].get("masked", before["pred"])
        if single["pred"] != before["pred"] or compatibility_change(before["pred"], alt):
            with Image.open(Path(bench) / r["image"]) as im:
                if pixel_hash(im) != r["pixel_sha256"]:
                    raise ValueError("Image differs from frozen input")
                one, two, fmt = choose(im, before, proposal, single, both, center[k])
        else:
            one, two, fmt = single, both, single
        result["ruled_line"][k] = one
        result["ruled_both"][k] = two
        result["ruled_format"][k] = fmt
    for method in result.keys() & methods.keys():
        for k, v in result[method].items():
            if v["pred"] != methods[method][k]["pred"]:
                raise ValueError(f"{k} failed direct verification of {method}")
    return dict(result)

"""Test an independent localized OCR proposal on the original frozen VLM."""

from __future__ import annotations

import torch

from ..interventions.word_check import contrast, decisions
from ..interventions.word_consensus import complete, proposals, revise, METHODS
from ..interventions.word_views import compact

VERIFY = ("line", "raw", "agreement", "replicated", "four", "mode")
TESTS = ("direct", "localized", "joint", "greedy", "local", "remote", "blank")


def key(edit):
    return str(edit["start"]), tuple(edit["box"]), edit["old"], edit["new"]


def candidates(base, regions):
    if base["at_limit"]:
        return {k: [] for k in METHODS}
    return proposals(base["pred"], regions)


def requests(claims):
    return {key(e): e for k in VERIFY for e in claims[k]}


@torch.inference_mode()
def verify(context, image, claims):
    """Cache each comparison once. No word label or source metadata is available."""
    checks = []
    for edit in requests(claims).values():
        crop = image.crop(edit["box"])
        score = contrast(context, crop, edit["old"], edit["new"])
        free = next(context.greedy(context.prepare([crop], "text"), limit=48))
        checks.append(dict(edit=edit, score=score, free=free))
    return checks


def supported(item):
    if item["score"].get("annotated", False):
        raise ValueError("Do not evaluate an annotated proposal")
    flags = decisions(item["score"].get("scores", [0.0] * 4))
    flags["joint"] = flags["direct"] and flags["localized"]
    free = item["free"]
    flags["greedy"] = not free["truncated"] and compact(free["pred"]) == item["edit"]["new"]
    return flags


def variants(base, regions, checks=None):
    """Return baseline and literal edits, plus support tests if the model has been run."""
    raw = base["pred"]
    claims = candidates(base, regions)
    result = {"baseline": dict(pred=raw, edits=[])}
    for method in (None, "raw", "mode", "replicated", "four"):
        text = complete(regions, method)
        result["ctc_" + (method or "line")] = dict(pred=text, edits=None)
    for method, edits in claims.items():
        result[method] = dict(pred=revise(raw, edits), edits=edits)
    if checks is not None:
        table = {key(r["edit"]): supported(r) for r in checks}
        if len(table) != len(checks) or set(table) != set(requests(claims)):
            raise ValueError("Duplicate or stale local verification")
        for method in VERIFY:
            for test in TESTS:
                edits = [e for e in claims[method] if table[key(e)][test]]
                result[method + "_" + test] = dict(pred=revise(raw, edits), edits=edits)
    return result

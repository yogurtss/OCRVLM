"""Ask whether a very short response should have stopped, then verify on a separate grid."""

from __future__ import annotations

from functools import lru_cache

import torch

from ..metrics.behavior import distance
from ..tracing.region_stop import region_stop
from .document_evidence import _path, _resolution, valid_proposal
from .document_guard import reject_switch
from .line_scope import letters
from .view_replay import resample


def expansion(base, alt):
    a, b = letters(base), letters(alt)
    return len(a) >= 4 and 2 * len(b) >= 3 * len(a) and 10 * distance(a, b[: len(a)]) <= 3 * len(a)


def concordant(a, b):
    a, b = "".join(a.split()), "".join(b.split())
    return bool(a and b and 5 * distance(a, b) <= max(len(a), len(b)))


def select(task, original, parent, observation, margin):
    """No metadata or reference. Return the main decision and paired control readings."""
    before, current = original["pred"], parent["pred"]
    old = current
    if parent.get("route") == "grid" and reject_switch(task, before, current):
        old = before
    outputs = dict(
        document_extent=old,
        extent_only=old,
        confirm_only=old,
        grid_medoid=old,
        grid_retry=before,
        grid_resample=parent.get("alternate", old),
        no_stop_test=old,
    )
    alt = observation.get("proposal")
    check = observation.get("verification")
    if not alt:
        return outputs, "no_proposal"
    outputs["grid_resample"] = alt
    if original["at_limit"]:
        outputs["grid_retry"] = alt
    # Do not trust the posterior switch if we asked for verification and it failed.
    outputs.update(document_extent=before, confirm_only=before, no_stop_test=before)
    if not check:
        return outputs, "no_verification"
    ab, ac, bc = distance(before, alt), distance(before, check), distance(alt, check)
    totals = [ab + ac, ab + bc, ac + bc]
    outputs["grid_medoid"] = (before, alt, check)[totals.index(min(totals))]
    major = task == "text" and (original["at_limit"] or expansion(before, alt))
    if major:
        outputs["extent_only"] = before
        if not concordant(alt, check):
            return outputs, "extent_disagreement"
        outputs["no_stop_test"] = alt
        if not original["at_limit"]:
            odds = [row["stop"] for row in observation.get("termination", [])]
            if len(odds) != 3 or odds[0] - max(odds[1:]) <= margin:
                return outputs, "weak_termination_change"
        outputs.update(document_extent=alt, extent_only=alt)
        return outputs, "retry" if original["at_limit"] else "expanded"
    if not valid_proposal(task, before, alt) or reject_switch(task, before, alt):
        return outputs, "protected"
    if old == alt and bc < ac:
        outputs.update(document_extent=alt, confirm_only=alt, no_stop_test=alt)
        return outputs, "confirmed"
    if alt == check:
        outputs.update(document_extent=alt, no_stop_test=alt)
        return outputs, "agreement"
    return outputs, "vote_failed"


@torch.inference_mode()
def review_region(adapter, decode, image, task, cached, parent, limit, *, grid):
    """Use only the baseline and its own document_evidence record. Never generate a hybrid."""
    before, n = cached["pred"], cached["n_tokens"]
    retry = task == "text" and cached["at_limit"]
    alt, size = parent.get("alternate"), parent.get("alternate_tokens")
    observed = {}

    def answer():
        choices, reason = select(task, cached, parent, observed, grid["margin"])
        text = choices["document_extent"]
        if text == before:
            tokens = n
        elif text == alt:
            tokens = size
        elif text == parent["pred"]:
            tokens = parent["n_tokens"]
        else:
            raise ValueError("Non-proposed text")
        return text, tokens, dict(
            route="extent" if text != before else "unchanged",
            triggers=int(text != before),
            reason=reason,
            observation=observed,
        )

    if not alt and not retry:
        return answer()
    low, high = _resolution(adapter, grid["area"])
    row = dict(task=task, sample_id="extent")
    budget = min(limit, grid["cap"] + 1)

    @lru_cache(maxsize=3)
    def prepare(key):
        source = image
        if key != "original":
            source = resample(image, grid[key], key == "scale", low, high)
        return adapter.prepare(source, row)

    if retry:
        alt, size, _ = decode(prepare("scale"), task, budget, "baseline")
    if not alt or alt == before or "�" in alt or not alt.strip() or not size or size >= budget:
        return answer()
    observed.update(proposal=alt, proposal_tokens=size)
    verified, count, _ = decode(prepare("verify"), task, budget, "baseline")
    if verified.strip() and "�" not in verified and count < budget:
        observed.update(verification=verified, verification_tokens=count)
    if task == "text" and not retry and expansion(before, alt):
        original = _path(adapter.tok, cached)
        if original:
            observed.update(
                native="token_ids" in cached,
                termination=[
                    region_stop(adapter, prepare(key), original[:-1])
                    for key in ("original", "scale", "verify")
                ],
            )
    return answer()

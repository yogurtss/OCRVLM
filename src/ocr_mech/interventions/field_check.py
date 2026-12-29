"""Review numeric deletions and width conflicts separately from character recognition."""

from __future__ import annotations

import math
import re
import unicodedata

from ..adapters.ctc import path_log_probs
from .span_fusion import lattice, spans


def decimal_changes(base, primary, margin):
    """Require some VLM support when an accepted span changes the count of digits."""
    if not primary.get("scores"):
        return primary["pred"], 0
    start = primary.get("compacted", base)
    other = primary["line_read"]
    choices = lattice(start, other, primary["regions"])
    mask = primary["selected"]
    if choices[mask] != primary["pred"]:
        raise ValueError("Candidate lattice did not reproduce the selected text")
    original = mask
    for j, (i, k, a, b) in enumerate(primary["regions"]):
        if not mask & (1 << j):
            continue
        if sum(c.isdecimal() for c in start[i:k]) == sum(c.isdecimal() for c in other[a:b]):
            continue
        gains = [
            edge.get("sum", edge["full"])
            for edge in primary["cover_edges"]
            if edge["position"] == j
        ]
        if not gains or min(gains) < -margin:
            mask ^= 1 << j
    return choices[mask], (original ^ mask).bit_count()


def pair_widths(text, other):
    """Exchange only uniquely anchored width variants. Return both directions."""
    if not text or not other or max(len(text), len(other)) > 192:
        return text, other, 0
    a = [unicodedata.normalize("NFKC", c) for c in text]
    b = [unicodedata.normalize("NFKC", c) for c in other]
    left, right = list(text), list(other)
    i = j = changes = 0
    for p, q, s, t in [*spans(a, b, 4), (len(a), len(a), len(b), len(b))]:
        if a[i:p] != b[j:s]:
            raise ValueError("Disconnected shared anchor")
        for x, y in zip(range(i, p), range(j, s), strict=True):
            u, v = text[x], other[y]
            if (
                u != v
                and unicodedata.category(u).startswith("P")
                and unicodedata.category(v).startswith("P")
                and unicodedata.east_asian_width(u) != unicodedata.east_asian_width(v)
            ):
                left[x], right[y] = v, u
                changes += 1
        i, j = q, t
    return "".join(left), "".join(right), changes


def simple_inline(text):
    """Plain-text rendering for a single, unambiguous arithmetic expression."""

    def convert(match):
        body = match[1]
        for symbol, rendered in ((r"\times", "×"), (r"\div", "÷"), (r"\pm", "±"), (r"\cdot", "·")):
            body = re.sub(re.escape(symbol) + r"(?![A-Za-z])", rendered, body)
        if not re.fullmatch(r"[a-zA-Z0-9.,+\-×÷±·=/ ]+", body):
            return match[0]
        return body

    return re.sub(r"\\\(([^()\n]+)\\\)", convert, text)


def check_fields(ctc, image, base, primary, *, margin, width_margin):
    """An optional postprocessor. It has no access to metadata or references."""
    start = primary["pred"]
    if primary.get("route") == "scope" or primary.get("reason") in {
        "multiple_bands",
        "ambiguous_band",
        "uncertain_line_count",
        "encoding",
    }:
        return start, {"reason": "protected"}
    text, vetoed = decimal_changes(base, primary, margin)
    details = dict(numeric_vetoes=vetoed, numeric=text)
    # A span that crosses half of an inline formula can leave an orphan marker.
    # Recover the original math as one unit. Do not interpret arbitrary TeX.
    if text.count(r"\(") != text.count(r"\)") and base.count(r"\(") == base.count(r"\)"):
        text = simple_inline(base)
        details["repaired"] = text
    other = primary.get("line_read")
    alt, reverse, count = pair_widths(text, other)
    if not count:
        return text, details
    reading, prob = ctc.read(image)
    if reading != other:
        return text, dict(details, reason="auxiliary_drift")
    scores = path_log_probs(prob, ctc.alphabet, [text, alt, other, reverse])
    if any(value is None for value in scores.values()):
        return text, dict(details, reason="unsupported_width")
    # Both contexts must support the same change. Treat identical contexts once.
    gain = min(scores[alt] - scores[text], scores[other] - scores[reverse]) / count
    if not math.isfinite(gain):
        raise ValueError("Non-finite width score")
    details.update(width_alt=alt, width_changes=count, width_gain=gain)
    return (alt if gain > width_margin else text), details

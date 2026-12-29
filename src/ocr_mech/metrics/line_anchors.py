"""Visible reference fragments around individual OCR substitutions in a full line."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache

from ..interventions.line_scope import letters
from .best_substring import distances
from .line_overlap import tokens

CATEGORIES = ("unregistered", "ambiguous", "donor", "both", "target", "neither")


@lru_cache(maxsize=4096)
def _unique(text: str, size: int):
    """Require uniqueness even when a repeated fragment overlaps itself."""
    index = {}
    for i in range(len(text) - size + 1):
        part = text[i:i + size]
        index[part] = i if part not in index else -1
    return index


def replacements(truth: str, old: str, new: str, size: int):
    """Count replaced single symbols with matching unique left and right fragments."""
    if size < 1:
        raise ValueError("Empty context")
    if old == new:
        return 0, 0
    a, b, c = (_unique(t, size) for t in (truth, old, new))
    up = down = 0
    for i in range(size, len(truth) - size):
        left, right = truth[i - size:i], truth[i + 1:i + 1 + size]
        if a[left] < 0 or a[right] < 0:
            continue
        j, k = b.get(left, -1), c.get(left, -1)
        if j < 0 or k < 0:
            continue
        if b.get(right) != j + size + 1 or c.get(right) != k + size + 1:
            continue
        earlier = old[j + size] == truth[i]
        later = new[k + size] == truth[i]
        up += later and not earlier
        down += earlier and not later
    return up, down


def source(truth, donors, pred):
    """Require target-only four-grams to be absent from *every* registered neighbor."""
    if not donors:
        return "unregistered"
    center = set(tokens(truth))
    extra = {w for d in donors for w in tokens(d)}
    if not center - extra:
        return "ambiguous"
    words = set(tokens(pred))
    target = bool(words & (center - extra))
    donor = bool(words & (extra - center))
    if target:
        return "both" if donor else "target"
    return "donor" if donor else "neither"


def descriptions(gt, donors, base, after, size):
    x, y = distances(gt, base), distances(gt, after)
    truth, raw, new = (letters(text) for text in (gt, base, after))
    beyond = x.substring > y.full
    body = bool(truth and beyond and distances(truth, raw).substring > distances(truth, new).full)
    better, worse = replacements(truth, raw, new, size)
    old_side, new_side = source(gt, donors, base), source(gt, donors, after)
    return {
        "rows": 1, "beyond": int(beyond), "body_beyond": int(body),
        "anchored_repaired": int(bool(better)), "anchored_lost": int(bool(worse)),
        "new_exact": int(x.substring > 0 and not y.full),
        "donor_to_target": int(old_side == "donor" and new_side == "target"),
        "donor_to_both": int(old_side == "donor" and new_side == "both"),
        "target_to_donor": int(old_side == "target" and new_side == "donor"),
        **{"before_" + name: int(old_side == name) for name in CATEGORIES},
        **{"after_" + name: int(new_side == name) for name in CATEGORIES},
    }


def aggregate(observations):
    if not observations:
        raise ValueError("Missing observations")
    for subset in ("all", "beyond"):
        # Keep all zero-count columns even if no prediction satisfies the condition.
        counts = Counter(dict.fromkeys(observations[0], 0))
        for record in observations:
            if subset == "all" or record["beyond"]:
                counts.update(record)
        for when in ("before_", "after_"):
            if sum(counts[when + k] for k in CATEGORIES) != counts["rows"]:
                raise ValueError("Non-exclusive source counts")
        yield dict(subset=subset, **counts)

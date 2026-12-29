"""Spontaneous ordered pairs of unique fragments from two sources in the same output line."""

from __future__ import annotations

from statistics import fmean

from ..data.margin_halves import VIEWS
from ..interventions.line_scope import letters
from .line_overlap import tokens
from .stop_probe import _estimate


def split_keys(own, other, excluded, width):
    """Retain a fragment only if every occurrence lies fully inside a single half."""
    if width < 1:
        raise ValueError("Empty substring")
    denied = {w for s in excluded for w in tokens(s, width)}
    result = {}
    for name, text, alternate in (("a", own, other), ("b", other, own)):
        content = letters(text)
        pieces = tokens(content, width)
        half = len(content) // 2
        banned = denied | set(tokens(alternate, width))
        for suffix, start, end in (("l", 0, half), ("r", len(content) - half, len(content))):
            valid = set(tokens(content[start:end], width))
            conflicts = {w for i, w in enumerate(pieces) if i < start or i + width > end}
            result[name + suffix] = valid - banned - conflicts
    return result


def locations(text, keys, width):
    where = {name: [] for name in keys}
    for i, line in enumerate(text.splitlines()):
        for j, word in enumerate(tokens(line, width)):
            for name, group in keys.items():
                if word in group:
                    where[name].append((i, j))
    return where


def event(where, kind, width):
    """Order and no overlapping letters on the same line are jointly required."""
    left = where[kind[0] + "l"]
    right = where[kind[1] + "r"]
    return int(any(i == j and x + width <= y for i, x in left for j, y in right))


def crossed_score(where, assignment, width):
    a, b = assignment
    left, right = (bool(where[a + "l"]), bool(where[b + "r"]))
    present = event(where, assignment, width)
    absent = event(where, assignment[::-1], width)
    return dict(
        joined=present, reverse=absent, exclusive=int(present and not absent),
        unordered=int(left and right), left_only=int(left and not right),
        right_only=int(right and not left), neither=int(not left and not right),
        left=int(left), right=int(right), wrong_left=int(bool(where[b + "l"])),
        wrong_right=int(bool(where[a + "r"])), contrast=present - absent,
    )


def sides(positions, prefix):
    """A positive early/late interaction means sources are read in spatial order."""
    result = {}
    for suffix in ("l", "r"):
        def score(key):
            group = positions[prefix + key]
            return int(bool(group["a" + suffix])) - int(bool(group["b" + suffix]))

        aa, ab, ba, bb = (score(order) for order in ("aa", "ab", "ba", "bb"))
        result["left_" + suffix] = (aa - ba + ab - bb) / 4
        result["right_" + suffix] = (aa - ab + ba - bb) / 4
    result["interaction"] = (
        result["left_l"] - result["right_l"] + result["right_r"] - result["left_r"]
    ) / 2
    return result


def observations(reads, old, own, other, excluded, width):
    if set(reads) != set(VIEWS):
        raise ValueError("Incomplete free generation")
    keys = split_keys(own, other, excluded, width)
    pos = {name: locations(value["pred"], keys, width) for name, value in reads.items()}
    counts = dict(
        identifiable=int(all(keys.values())),
        duplicate=int(reads["aa"]["ids"] != reads["repeat"]["ids"]),
    )
    for current, prior in (("aa", "original"), ("bb", "swapped"), ("blank", "blank")):
        counts["drift_" + current] = int(reads[current]["ids"] != old[prior]["ids"])
        counts["mixed_" + current] = max(event(pos[current], k, width) for k in ("ab", "ba"))
    comparisons = {}
    for label, prefix in (("crossed", ""), ("mirror", "mirror_")):
        records = []
        for key in ("ab", "ba"):
            name = prefix + key
            rec = crossed_score(pos[name], key, width)
            records.append(dict(rec, truncated=int(reads[name]["truncated"])))
        comparisons[label] = records
        counts.update({prefix + k: v for k, v in sides(pos, prefix).items()})
    a, b = comparisons["crossed"], comparisons["mirror"]
    counts.update(
        joined_vs_mirror=fmean(x["joined"] - y["joined"] for x, y in zip(a, b, strict=True)),
        adjusted=counts["interaction"] - counts["mirror_interaction"],
    )
    return dict(host=[counts], **comparisons)


def summarize(pairs):
    if not pairs or any(len(p) != 2 for p in pairs):
        raise ValueError("Expect both hosts for every pair")
    for condition in ("crossed", "mirror", "host"):
        for key in pairs[0][0][condition][0]:
            grouped = [[r[key] for host in pair for r in host[condition]] for pair in pairs]
            n = 2 if condition == "host" else 4
            if any(len(group) != n for group in grouped):
                raise ValueError("Missing prediction")
            avg = [fmean(group) for group in grouped]
            yield dict(
                condition=condition, metric=key, pairs=len(pairs), n=len(pairs) * n,
                total=sum(map(sum, grouped)), **_estimate(avg),
            )

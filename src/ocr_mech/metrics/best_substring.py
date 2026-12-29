"""Reference-assisted bounds on fixing a transcript by removing text at its ends."""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

from .dataset_scores import line_counts, paired_ci


class Distances(NamedTuple):
    full: int
    suffix: int
    prefix: int
    substring: int

    @property
    def left(self):
        """Effect of allowing a leading cut, averaged over the two orders of the cuts."""
        return (self.full - self.suffix + self.prefix - self.substring) / 2

    @property
    def right(self):
        return (self.full - self.prefix + self.suffix - self.substring) / 2


def _last_row(truth: str, read: str, *, skip_start: bool) -> list[int]:
    # Each terminal cell compares to a prefix of 'read'. Free leading insertions
    # also allow choosing any starting offset before that cell.
    costs = [0] * (len(read) + 1) if skip_start else list(range(len(read) + 1))
    for i, a in enumerate(truth, 1):
        row = [i]
        for j, b in enumerate(read, 1):
            row.append(min(row[-1] + 1, costs[j] + 1, costs[j - 1] + (a != b)))
        costs = row
    return costs


@lru_cache(maxsize=32768)
def distances(truth: str, read: str) -> Distances:
    if not truth:
        raise ValueError("Missing original transcript")
    if truth == read:
        return Distances(0, 0, 0, 0)
    primary = _last_row(truth, read, skip_start=False)
    free = _last_row(truth, read, skip_start=True)
    if primary[-1] != line_counts(truth, read)[2]:
        raise ValueError("Different edit conventions")
    return Distances(primary[-1], free[-1], min(primary), min(free))


def summarize(rows, baseline, method):
    """A strict gain over any unmodified substring is measured separately on each row."""
    ids = {r["sample_id"] for r in rows}
    if not ids or len(ids) != len(rows) or not (ids <= baseline.keys() and ids <= method.keys()):
        raise ValueError("Missing or repeated line")
    before, after, u, v = [], [], [], []
    reduced = 0
    for r in rows:
        key, gt = r["sample_id"], r["gt"]
        a, b = baseline[key]["pred"], method[key]["pred"]
        reduced += int(a != b and b in a)
        for text, values, scores in ((a, before, u), (b, after, v)):
            profile = distances(gt, text)
            values.append(profile)
            scores.append((r["group_id"], profile.substring, len(gt)))
    pairs = list(zip(before, after, strict=True))
    full, new = sum(p.full for p in before), sum(p.full for p in after)
    best, now = sum(p.substring for p in before), sum(p.substring for p in after)
    head = sum(a.left - b.left for a, b in pairs)
    tail = sum(a.right - b.right for a, b in pairs)
    if head + tail + best - now != full - new:
        raise ValueError("Inconsistent boundary accounting")
    chars = sum(len(r["gt"]) for r in rows)
    lo, hi = paired_ci(v, u)
    return dict(
        n=len(rows), groups=len({r["group_id"] for r in rows}), chars=chars,
        raw_edits=full, edits=new, saved=full - new, raw_best=best, best=now,
        raw_head=sum(p.left for p in before), raw_tail=sum(p.right for p in before),
        head_saved=head, tail_saved=tail, boundary_saved=head + tail, residual_saved=best - now,
        residual_gain=(best - now) / chars, low=lo, high=hi,
        improved=sum(a.full > b.full for a, b in pairs),
        worsened=sum(a.full < b.full for a, b in pairs),
        gross_saved=sum(max(0, a.full - b.full) for a, b in pairs),
        beyond=sum(a.substring > b.full for a, b in pairs),
        beyond_edits=sum(max(0, a.substring - b.full) for a, b in pairs),
        residual_wins=sum(a.substring > b.substring for a, b in pairs),
        residual_losses=sum(a.substring < b.substring for a, b in pairs),
        exact_in_raw=sum(a.full > 0 and a.substring == 0 for a in before),
        rescued=sum(a.full > 0 and b.full == 0 for a, b in pairs),
        new_exact=sum(a.substring > 0 and b.full == 0 for a, b in pairs),
        harmed=sum(a.full == 0 and b.full > 0 for a, b in pairs), literal_trim=reduced,
    )

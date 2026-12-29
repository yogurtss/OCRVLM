"""Compare the very same diagnostic substring at two measured exposures."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from statistics import fmean

from .dataset_scores import line_counts
from .exchange_directions import two_sided
from .line_overlap import tokens
from ..interventions.line_scope import letters


@dataclass(frozen=True)
class Edge:
    target: int
    donor: int
    side: str
    ink: float
    opposite: int | None = None

    def __post_init__(self):
        if self.side not in {"above", "below"} or not 0 <= self.ink <= 1:
            raise ValueError("Invalid exposure or orientation")
        if self.target == self.donor:
            raise ValueError("A target may not be its own neighbor")


@dataclass(frozen=True)
class Pair:
    high: Edge
    low: Edge
    target_keys: frozenset[str]
    donor_keys: frozenset[str]
    span_count: int


def match(edges, labels, width=12, *, distinct_blocks=False):
    """No recognition output enters pairing. Resolve ties by physical line IDs."""
    if width < 4 or len({(e.target, e.side) for e in edges}) != len(edges):
        raise ValueError("Expected a single edge per target and side, and width >= 4")
    references = {e.target for e in edges}
    centers = {i: set(tokens(labels[i], width)) for i in references}
    grams = {i: set(tokens(t)) for i, t in labels.items()}
    sizes = {i: len(letters(labels[i])) for i in references}
    by_word = defaultdict(set)
    for e in edges:
        if e.ink <= 0.25:
            for word in centers[e.target]:
                by_word[e.side, word].add(e)
    candidates = []
    for hi in edges:
        if hi.ink <= 0.25:
            continue
        i = hi.target
        pool = {lo for g in centers[i] for lo in by_word[hi.side, g]}
        for lo in pool:
            j = lo.target
            if i // 80 == j // 80 or len({i, j, hi.donor, lo.donor}) < 4:
                continue
            others = set()
            for e in (hi, lo):
                if e.opposite is not None:
                    others.update(grams[e.opposite])
            donor_keys = (grams[hi.donor] & grams[lo.donor]) - grams[i] - grams[j] - others
            if not donor_keys:
                continue
            target_keys = (grams[i] & grams[j]) - grams[hi.donor] - grams[lo.donor] - others
            count = len(centers[i] & centers[j])
            rank = (-count, -len(donor_keys), abs(sizes[i] - sizes[j]), i, j, hi.donor, lo.donor, hi.side)
            pair = Pair(hi, lo, frozenset(target_keys), frozenset(donor_keys), count)
            candidates.append((rank, pair))
    matched = []
    used, blocked = set(), set()
    for _, pair in sorted(candidates, key=lambda item: item[0]):
        a, b = pair.high, pair.low
        numbers = {a.target, a.donor, b.target, b.donor}
        blocks = {a.target // 80, b.target // 80}
        if numbers & used or (distinct_blocks and blocks & blocked):
            continue
        matched.append(pair)
        used.update(numbers)
        blocked.update(blocks)
    return len(candidates), matched


def compare(pairs, predictions, labels):
    """Preserve a common target and donor dictionary for the two directions."""
    if not pairs:
        raise ValueError("Missing matched pairs")
    totals = Counter()
    for pair in pairs:
        hits = []
        for arm, edge in (("high", pair.high), ("low", pair.low)):
            value = predictions[edge.target]
            ngrams = set(tokens(value))
            target = bool(pair.target_keys & ngrams)
            adjacent = bool(pair.donor_keys & ngrams)
            hits.append(adjacent)
            chars, _, edits, *_ = line_counts(labels[edge.target], value)
            totals[arm + "_donor"] += int(adjacent)
            totals[arm + "_target"] += int(target)
            totals[arm + "_chars"] += chars
            totals[arm + "_edits"] += edits
        totals["both"] += int(all(hits))
        totals["neither"] += int(not any(hits))
    a = totals["high_donor"] - totals["both"]
    b = totals["low_donor"] - totals["both"]
    return dict(
        pairs=len(pairs), above=sum(p.high.side == "above" for p in pairs),
        blocks=len({e.target // 80 for p in pairs for e in (p.high, p.low)}),
        target_identifiable=sum(bool(p.target_keys) for p in pairs),
        high_ink=fmean(p.high.ink for p in pairs), low_ink=fmean(p.low.ink for p in pairs),
        high_only=a, low_only=b, difference=(a - b) / len(pairs), p_symmetry=two_sided(a, b),
        **totals,
    )

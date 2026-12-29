"""Evaluation only. Never pass the source or the edited transcript to an OCR policy."""

from collections import Counter
from functools import lru_cache

from .behavior import aligned_intervals


def contrast(row, span):
    """Return a minimal pair. All other writing (including other mistakes) stays fixed."""
    original = row["gt"]
    i = span["pos"]
    j = i + (2 if span["type"] == "swap" else 1)
    corrected = row["canonical"]
    if not (0 <= i < j <= len(original) == len(corrected)) or original[i:j] == corrected[i:j]:
        raise ValueError("Expected an aligned substitution or transposition")
    return i, j, original, original[:i] + corrected[i:j] + original[j:]


def locate(pair, text):
    """Require the two hypotheses to agree on the same unique alignment."""
    i, j, source, alt = pair
    a = aligned_intervals(source, text, [(i, j)])[0]
    b = aligned_intervals(alt, text, [(i, j)])[0]
    return a if a == b else None


@lru_cache(maxsize=4096)
def reading(pair, text):
    bounds = locate(pair, text)
    if bounds is None:
        return "ambiguous"
    i, j, source, alt = pair
    got = text[slice(*bounds)]
    if got == source[i:j]:
        return "source"
    if got == alt[i:j]:
        return "corrected"
    return "other"


def transitions(rows, base, predictions):
    counts = Counter()
    for row in rows:
        k = row["sample_id"]
        for span in row["spans"]:
            pair = contrast(row, span)
            before = reading(pair, base[k]["pred"])
            after = reading(pair, predictions[k]["pred"])
            counts[before, after] += 1
    if not counts:
        return {}
    return {
        "aligned_source": sum(n for (_, b), n in counts.items() if b == "source"),
        "aligned_corrected": sum(n for (_, b), n in counts.items() if b == "corrected"),
        "aligned_other": sum(n for (_, b), n in counts.items() if b == "other"),
        "aligned_ambiguous": sum(n for (_, b), n in counts.items() if b == "ambiguous"),
        "prior_to_source": counts["corrected", "source"],
        "source_to_prior": counts["source", "corrected"],
        "source_lost": sum(n for (a, b), n in counts.items() if a == "source" and b != "source"),
        "transitions": {f"{a}_to_{b}": n for (a, b), n in sorted(counts.items())},
    }

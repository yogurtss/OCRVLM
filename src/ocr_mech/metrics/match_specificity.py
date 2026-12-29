"""Check attribution sensitivity to gaps and overlap with the central transcription."""

from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
import unicodedata

from .dataset_scores import paired_ci
from .line_overlap import order, tokens

CHECKS = (
    ("original", 4),
    ("continuous", 4),
    ("unshared", 4),
    ("strict", 4),
    ("strict", 6),
    ("strict", 8),
)


@lru_cache(maxsize=8192)
def substrings(text, width, continuous=False):
    if width < 1:
        raise ValueError("Invalid attribution width")
    if not continuous:
        return frozenset(tokens(text, width))
    normalized = unicodedata.normalize("NFKC", text)
    return frozenset(
        normalized[j : j + width]
        for j in range(len(normalized) - width + 1)
        if normalized[j : j + width].isalnum()
    )


@lru_cache(maxsize=4096)
def windows(pred, target, width):
    """Record all occurrences with positions before stripping punctuation."""
    norm = unicodedata.normalize("NFKC", pred)
    positions = [i for i, c in enumerate(norm) if c.isalnum()]
    anchors = substrings(target, 4)
    reserved = {
        j
        for start, piece in enumerate(tokens(pred, 4))
        if piece in anchors
        for j in range(start, start + 4)
    }
    return tuple(
        (
            word,
            positions[i + width - 1] - positions[i] == width - 1,
            all(j not in reserved for j in range(i, i + width)),
        )
        for i, word in enumerate(tokens(pred, width))
    )


def claims(pred, target, a, b, others=(), *, exchange=False):
    """Symmetric candidates, with the original definitions before stricter checks."""
    prior = None
    for name, width in CHECKS:
        contiguous = name in {"continuous", "strict"}
        independent = name in {"unshared", "strict"}
        transcript = {
            text
            for text, literal, clear in windows(pred, target, width)
            if (not contiguous or literal) and (not independent or clear)
        }
        denied = set(substrings(target, width))
        if independent or exchange:
            for ref in others:
                denied.update(substrings(ref, width))
        feats = []
        for ref, other in ((a, b), (b, a)):
            allowed = substrings(ref, width, contiguous) - denied
            if independent or exchange:
                allowed -= substrings(other, width)
            feats.append(int(bool(transcript & allowed)))
        if prior is None:
            prior = feats
        if width == 4 and any(x > y for x, y in zip(feats, prior, strict=True)):
            raise ValueError("Stricter four-character criterion admitted a new attribution")
        yield (name, width), tuple(feats)


def natural(rows, system, links, labels):
    """Always resample complete source groups. A double-sided host can have two links."""
    if not rows or len(rows) != len(system) or set(system) != {r["sample_id"] for r in rows}:
        raise ValueError("Mismatched line systems")
    table = defaultdict(list)
    for r in rows:
        index, gt = r["meta"]["row_index"], r["gt"]
        if labels[index] != gt:
            raise ValueError("Changed target")
        pred = system[r["sample_id"]]["pred"]
        for side, link in links[index].items():
            a, b = (labels[link[k]] for k in ("donor", "control"))
            other = [labels[v["donor"]] for k, v in links[index].items() if k != side]
            expected = order(pred, gt, a, b, side)
            for key, result in claims(pred, gt, a, b, other):
                if key[0] == "original" and result != (expected["donor"], expected["control"]):
                    raise ValueError("Original registered hit changed")
                table[key].append((r["group_id"], *result))
    for (name, width), items in table.items():
        donor = [(g, x, 1) for g, x, _ in items]
        control = [(g, y, 1) for g, _, y in items]
        low, high = paired_ci(control, donor)
        x, y = sum(i for _, i, _ in items), sum(i for _, _, i in items)
        yield dict(
            check=name,
            width=width,
            n=len(items),
            groups=len({g for g, _, _ in items}),
            donor=x,
            control=y,
            effect=(x - y) / len(items),
            low=low,
            high=high,
        )


def direction(reads, expected, gt, a, b, others):
    report = defaultdict(dict)
    for name in ("original", "swapped", "swapped_reflected", "blank", "swapped_filtered"):
        for key, value in claims(reads[name]["pred"], gt, a, b, others, exchange=True):
            if key[0] == "original" and value != (expected[name]["own"], expected[name]["alien"]):
                raise ValueError("Original transplant hit changed")
            report[key][name] = value
    return report


def exchanged(pairs):
    if not pairs or any(len(t) != 2 for t in pairs):
        raise ValueError("Need both exchange directions")
    for check, width in CHECKS:
        info = [t[check, width] for pair in pairs for t in pair]
        columns = {
            name + "_" + label: sum(row[name][j] for row in info)
            for name in info[0]
            for j, label in enumerate(("own", "alien"))
        }
        weights = [
            (i // 2, (a - b - c + d) / 2, 1)
            for i, row in enumerate(info)
            for a, b in (row["original"],)
            for c, d in (row["swapped"],)
        ]
        low, high = paired_ci([(j, 0, 1) for j, _, _ in weights], weights, seed=20261227)
        yield dict(
            check=check,
            width=width,
            n=len(info),
            groups=len(pairs),
            **columns,
            effect=sum(s for _, s, _ in weights) / len(weights),
            low=low,
            high=high,
        )

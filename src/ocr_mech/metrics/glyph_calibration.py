"""Whole-line primary scores and choice diagnostics for native runner-up probes."""

from __future__ import annotations

from collections import Counter, defaultdict

from ..interventions.glyph_calibration import METHODS, choices
from .behavior import edit_grid
from .dataset_scores import line_counts, matrix_pair
from .evidence import measure


def possible_targets(pred, gt, index):
    """All characters at a slot under minimum edit cost, then minimum gaps.

    A slot may align to an insertion (None). Use both candidate histories when
    distinguishing genuine third characters from ambiguous alignments.
    """
    if not 0 <= index < len(pred):
        raise ValueError("Invalid prediction index")
    n, m = len(pred), len(gt)
    scale = n + m + 1
    front = edit_grid(pred, gt)
    back = edit_grid(pred[::-1], gt[::-1])
    cost = front[n][m]
    result = set()
    for j in range(m + 1):
        head = front[index][j]
        tail = back[n - index - 1]
        if head + scale + 1 + tail[m - j] == cost:
            result.add(None)
        if j < m and head + scale * (pred[index] != gt[j]) + tail[m - j - 1] == cost:
            result.add(gt[j])
    if not result:
        raise ValueError("No optimal alignment for candidate slot")
    return result


def disposition(before, gt, index, alt):
    after = before[:index] + alt + before[index + 1 :]
    delta = line_counts(gt, before)[2] - line_counts(gt, after)[2]
    targets = possible_targets(before, gt, index) | possible_targets(after, gt, index)
    if len(targets) > 1:
        kind = "ambiguous"
    else:
        target = next(iter(targets))
        if target is None:
            kind = "insertion"
        elif target == before[index]:
            kind = "first_true"
        elif target == alt:
            kind = "second_true"
        else:
            kind = "neither"
    return {1: "improved", -1: "worsened", 0: "same"}[delta], kind


def summarize(rows, base, observations):
    ids = {r["sample_id"] for r in rows}
    if len(ids) != len(rows) or ids != base.keys() or ids != observations.keys():
        raise ValueError("Need complete matching predictions and observations")
    # Finish all decoding decisions before consulting any reference.
    systems = {"baseline": base, **{k: {} for k in METHODS}}
    for key in sorted(ids):
        for method, text in choices(base[key]["pred"], observations[key]).items():
            systems[method][key] = dict(pred=text)
    meta = Counter(
        replayed=0,
        drift=0,
        close_tokens=0,
        available=0,
        attempted=0,
        evaluated=0,
        glyph_lines=0,
        missing=0,
        width=0,
        encoding=0,
        line_skips=0,
        line_encoding=0,
    )
    counts = defaultdict(Counter)
    for row in rows:
        key = row["sample_id"]
        obs, prior = observations[key], base[key]["pred"]
        if "skipped" in obs:
            meta[{"line": "line_skips", "encoding": "line_encoding"}[obs["skipped"]]] += 1
        else:
            meta["replayed"] += 1
            meta["drift"] += obs["drift"]
            meta["close_tokens"] += obs["ambiguous"]
            meta["available"] += obs["available"]
        used = False
        for item in obs["candidates"]:
            meta["attempted"] += 1
            if "skipped" in item:
                reason = item["skipped"]
                meta["missing" if reason == "font" else reason] += 1
                continue
            meta["evaluated"] += 1
            used = True
            i = item["index"]
            effect, kind = disposition(prior, row["gt"], i, item["other"])
            for method in METHODS:
                if systems[method][key]["pred"][i] != prior[i]:
                    counts[method][effect] += 1
                    counts[method][kind] += 1
                    counts[method]["accepted"] += 1
        meta["glyph_lines"] += int(used)
    fields = (
        "accepted",
        "improved",
        "worsened",
        "same",
        "ambiguous",
        "insertion",
        "neither",
        "first_true",
        "second_true",
    )
    pairs = [("baseline", name, True) for name in systems]
    for record in measure(rows, systems, matrix_pair, pairs):
        diagnostics = {"slot_" + k: counts[record["method"]][k] for k in fields}
        yield dict(**meta, **diagnostics, **record)

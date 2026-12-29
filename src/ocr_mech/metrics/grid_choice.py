"""Separate avoiding harmful switches from selecting unchosen real OCR alternatives."""

from __future__ import annotations

from collections import defaultdict
from math import isfinite

from ..interventions.grid_choice import variants
from .dataset_scores import DATASETS, HME, OMNI, REAL, hme_hit
from .evidence import measure
from .omni_edit import page_id


CEILINGS = ("oracle_veto", "oracle_second", "oracle_third")


def minimum_page(costs):
    """Choose one (distance, denominator) per region to minimize the page ratio."""
    if not costs or any(not row for row in costs):
        raise ValueError("A page needs at least one real option for each target")
    for row in costs:
        for d, n in row:
            if not isinstance(d, int) or not isinstance(n, int) or not 0 <= d <= n or n == 0:
                raise ValueError("Expected integer edit pairs with nonempty denominators")
    p, q = map(sum, zip(*(row[0] for row in costs), strict=True))
    while True:

        def residual(pair):
            return q * pair[0] - p * pair[1]

        selected = [min(range(len(row)), key=lambda j, row=row: residual(row[j])) for row in costs]
        chosen = [row[i] for row, i in zip(costs, selected, strict=True)]
        x, y = map(sum, zip(*chosen, strict=True))
        if q * x == p * y:
            return selected
        if q * x > p * y:
            raise ValueError("Page selection increased the minimum distance")
        p, q = x, y


def attainable(rows, candidates, pair):
    """Reference-using diagnostics are evaluated only after all candidate sets are frozen."""
    pages = defaultdict(list)
    out = {}
    for r in rows:
        key, ds, task = r["sample_id"], DATASETS[r["source"]], r["task"]
        choices = candidates[key]
        if ds == HME or task == "table":
            values = [
                hme_hit(r, text) if ds == HME else pair(ds, task, r["gt"], text)[0]
                for text in choices
            ]
            if not all(isfinite(v) for v in values):
                raise ValueError("Nonfinite utility")
            out[key] = dict(pred=choices[values.index(max(values))])
        else:
            pages[page_id(r)].append((key, [pair(ds, task, r["gt"], text) for text in choices]))
    for regions in pages.values():
        selection = minimum_page([cost for _, cost in regions])
        for (key, _), j in zip(regions, selection, strict=True):
            out[key] = dict(pred=candidates[key][j])
    return out


def scores(rows, methods, pair):
    if not rows or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Need unique document targets")
    ds, task = DATASETS[rows[0]["source"]], rows[0]["task"]
    if ds not in (OMNI, REAL, HME):
        raise ValueError("Expected document or HME inputs")
    systems, candidates = defaultdict(dict), defaultdict(dict)
    counts = defaultdict(int)
    for r in rows:
        key = r["sample_id"]
        if (DATASETS[r["source"]], r["task"]) != (ds, task):
            raise ValueError("One dataset/task at a time")
        a, b, c = (methods[n][key] for n in ("baseline", "document_evidence", "document_extent"))
        options = variants(task, a, b, c)
        observation = c.get("observation", {})
        alt = b.get("alternate") or observation.get("proposal")
        third = observation.get("verification")
        counts["attempted"] += bool(b.get("grid_attempt") or observation.get("proposal"))
        counts["scored"] += bool(b.get("preferences"))
        counts["has_second"] += bool(alt)
        counts["has_third"] += bool(third)
        counts["three_distinct"] += int(bool(alt and third and third not in (a["pred"], alt)))
        counts["approved"] += options["protected"] != a["pred"]
        for method, text in options.items():
            systems[method][key] = dict(pred=text)
        pool = [a["pred"], options["protected"], alt, third]
        for n, ceiling in enumerate(CEILINGS, start=2):
            candidates[ceiling][key] = list(dict.fromkeys(y for y in pool[:n] if y is not None))
    for ceiling in CEILINGS:
        systems[ceiling] = attainable(rows, candidates[ceiling], pair)
    pairs = [("baseline", name, True) for name in systems]
    pairs += [
        ("protected", name, True) for name in systems if name not in ("protected", "baseline")
    ]
    pairs += [(a, b, True) for a, b in zip(CEILINGS[:-1], CEILINGS[1:], strict=True)]
    pairs += [(ref, "local_bc", True) for ref in ("local_b", "third_equal")]
    for result in measure(rows, systems, pair, pairs):
        name = result["method"]
        diagnostic = name in CEILINGS
        if diagnostic and result["delta"] * (1 if task == "table" or ds == HME else -1) < -1e-12:
            raise ValueError("A nested candidate pool cannot worsen the attainable value")
        yield dict(uses_reference=int(diagnostic), **counts, **result)

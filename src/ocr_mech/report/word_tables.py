"""Merge matched, raw-referenced word results without mixing five and six-view controls."""

from __future__ import annotations

from collections import defaultdict
from math import isclose, isfinite

from .evidence_tables import MODELS

FIELDS = (
    "model suite kind method reference n groups chars exact accuracy delta low high rescued harmed "
    "changes opposite edits cer"
).split()
PP6 = {"pp6", "single_ctc", "gap_ctc", "support_ctc", "equal_ctc", "gap_once"}
EXTRAS = ("ctc", "transformed_words", "transformed_views", "stripped")
ROSTER = {
    ("ordinary", "all"): 100, ("ordinary", "numbers"): 50, ("ordinary", "simple"): 50,
    ("controls", "all"): 736, ("controls", "numbers"): 140, ("controls", "letters"): 596,
    ("repeat", "all"): 136, ("siblings", "all"): 124,
}


def _parse(row):
    method = row["method"].removeprefix("literal_")
    item = {k: row[k] for k in FIELDS}
    for k in ("n", "groups", "chars", "exact", "rescued", "harmed", "changes", "opposite", "edits"):
        item[k] = int(item[k])
    for k in ("accuracy", "delta", "cer", "low", "high"):
        item[k] = float(item[k])
        if not isfinite(item[k]):
            raise ValueError("Non-finite word metric")
    if item["low"] > item["high"]:
        raise ValueError("Invalid confidence interval")
    item["ctc"] = method in PP6
    if row.get("ctc") and row["ctc"] != str(item["ctc"]):
        raise ValueError("Inconsistent use of PP6")
    if row["method"].startswith("literal_"):
        item["stripped"] = int(row["stripped"])
    elif row.get("stripped") and int(row["stripped"]):
        raise ValueError("Unexpected word wrapper removal")
    if row.get("transformed_words"):
        for key in ("transformed_words", "transformed_views"):
            item[key] = int(row[key])
    if method == "gap_once":
        item["transformed_words"] = item["transformed_views"] = int(row["triggered"])
    return item


def validate_words(row, baseline):
    """Verify score, denominator and exact transitions independently of all scoring scripts."""
    n, start, end = row["n"], baseline["exact"], row["exact"]
    if n < 1 or row["chars"] < 1 or any(
        row[k] != baseline[k] for k in ("n", "groups", "chars")
    ):
        raise ValueError("Different denominators")
    if not (
        0 <= row["rescued"] <= n - start and 0 <= row["harmed"] <= start
        and row["harmed"] + row["rescued"] <= row["changes"] <= n
        and end == start + row["rescued"] - row["harmed"]
        and 0 <= row.get("stripped", 0) <= n
    ):
        raise ValueError("Impossible word transitions")
    if not all(isclose(row[k], v, abs_tol=1e-12, rel_tol=0) for k, v in (
        ("accuracy", end / n), ("delta", (end - start) / n), ("cer", row["edits"] / row["chars"])
    )):
        raise ValueError("Incorrect word metric")
    if "transformed_words" in row:
        num = row["transformed_words"]
        expected = 1 if row["method"].removeprefix("literal_") == "gap_once" else 5
        if not 0 <= num <= n or row["transformed_views"] != num * expected:
            raise ValueError("Invalid additional image count")


def matched_words(rows):
    """Overlaps between the scoring scripts must agree on every shared statistic."""
    sets = defaultdict(dict)
    for row in rows:
        if row.get("reference") != "raw":
            continue
        value = _parse(row)
        group = row["suite"], row["kind"]
        if ROSTER.get(group) != value["n"] or row["model"] not in MODELS:
            raise ValueError(f"Unexpected word subset {group}")
        key = row["model"], row["method"]
        old = sets[group].setdefault(key, {})
        if any(old[k] != value[k] for k in old.keys() & value.keys()):
            raise ValueError(f"Different results for the same word method {key}")
        old.update(value)
    if sets.keys() != ROSTER.keys():
        raise ValueError("Missing word subsets")
    for group in ROSTER:
        table = sets[group]
        methods = sorted({method for _, method in table})
        if "raw" not in methods or len(table) != len(methods) * len(MODELS):
            raise ValueError(f"Missing paired word methods in {group}")
        for model in MODELS:
            base = table[model, "raw"]
            if any(
                base[k] != table[m, "raw"][k] for m in MODELS for k in ("n", "groups", "chars")
            ):
                raise ValueError("Inconsistent groups across models")
            for method in ["raw", *(m for m in methods if m != "raw")]:
                item = table[model, method]
                if method.startswith("literal_"):
                    parent = table[model, method.removeprefix("literal_")]
                    for k in ("transformed_words", "transformed_views"):
                        if k in parent:
                            item.setdefault(k, parent[k])
                            if item[k] != parent[k]:
                                raise ValueError("Different workload after formatting")
                validate_words(item, base)
                yield {k: item.get(k, "") for k in (*FIELDS, *EXTRAS)}

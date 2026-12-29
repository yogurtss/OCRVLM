"""Pack validated, aggregate-only comparisons for the offline research report."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

from .evidence_tables import MODELS, read_csv

# Native score changes stay in their own direction on disk and in numeric cells.
METRICS = {
    "ar": ("AR", 1),
    "cer": ("CER", -1),
    "text_edit": ("Edit", -1),
    "formula_edit": ("Edit", -1),
    "cdm": ("CDM", 1),
    "teds": ("TEDS", 1),
    "hit_rate": ("命中率", 1),
    "visible_rate": ("可见词出现率", 1),
    "word_accuracy": ("整词准确率", 1),
    "word_exact": ("整词准确率", 1),
}
IDENTITY = ("cohort", "dataset", "task", "protocol", "metric")
COUNTS = "n groups base_perfect perfect rescued harmed".split()


def word_rows(paths):
    """Use whole-word outcomes only. Rendered pairs have a separate unit of analysis."""
    for row in read_csv(paths):
        direct = "reference" in row
        if direct and row["reference"] != "raw":
            continue
        suite, kind = row["suite"], row["kind"]
        if suite.startswith("matched_") or (kind != "all" and suite != "controls"):
            continue
        sources = {
            "ordinary": "FUNSD",
            "controls": "FUNSD",
            "development": "CHAOS-Bench",
            "regression": "CHAOS-Bench",
            "repeat": "CHAOS-Bench",
            "siblings": "CHAOS-Bench",
        }
        if suite not in sources or (suite in {"siblings", "controls"} and not direct):
            raise ValueError(f"Unknown word suite {suite}")
        method = row["method"]
        n, correct = int(row["n"]), int(row["exact"])
        if not math.isclose(correct / n, float(row["accuracy"])):
            raise ValueError("Word accuracy differs from count")
        yield dict(
            row,
            cohort=suite if kind == "all" else f"{suite}_{kind}",
            dataset=sources[suite],
            reference="baseline",
            task="word",
            protocol="five_views" if direct else "word_box",
            metric="word_exact",
            score=row["accuracy"],
            method="baseline" if method == "raw" else method,
            ci_low=row["low"],
            ci_high=row["high"],
            perfect=correct,
            base_perfect=correct - int(row["rescued"]) + int(row["harmed"]),
        )


def cdm_rows(paths):
    for row in read_csv(paths):
        if row["method"] != "reference_self":
            yield dict(row, task="formula", protocol="cdm", score=row["cdm"])


def _number(row, key):
    value = float(row[key])
    if not math.isfinite(value):
        raise ValueError(f"Invalid {key}")
    return value


def pack(rows):
    """Keep independent comparisons separate even when n, dataset and metric coincide."""
    groups = defaultdict(dict)
    for row in rows:
        key = tuple(row[field] for field in IDENTITY)
        model, method = row["model"], row["method"]
        if not all(key) or row["metric"] not in METRICS:
            raise ValueError(f"Unknown comparison {key}")
        if row.get("reference", "baseline") != "baseline" or not method:
            raise ValueError("Expected a named method compared with the baseline")
        if model not in (*MODELS, "pp6") or (model, method) in groups[key]:
            raise ValueError(f"Unknown model or duplicate row {key} {model} {method}")
        groups[key][model, method] = row
    if not groups:
        raise ValueError("No observations")
    for key, group in groups.items():
        curves = {}
        n = int(next(iter(group.values()))["n"])
        for (model, method), row in group.items():
            parent = group.get((model, "baseline"))
            if not parent or any(int(row[k]) != int(parent[k]) for k in ("n", "groups")):
                raise ValueError("Missing matching baseline")
            size, blocks, before, after, rescued, harmed = (int(row[k]) for k in COUNTS)
            if not (
                size == n
                and 0 < blocks <= n
                and before == int(parent["perfect"])
                and 0 <= harmed <= before <= n
                and 0 <= rescued <= n - before
                and before + rescued - harmed == after
            ):
                raise ValueError("Inconsistent paired counts")
            score, delta = (_number(row, name) for name in ("score", "delta"))
            if not math.isclose(score - _number(parent, "score"), delta, abs_tol=1e-9):
                raise ValueError("Inconsistent paired score")
            if method == "baseline":
                if rescued or harmed:
                    raise ValueError("Baseline cannot have transitions against itself")
                continue
            low, high = (_number(row, name) for name in ("ci_low", "ci_high"))
            if low > high:
                raise ValueError("Reversed interval")
            curve = curves.setdefault(
                model,
                {
                    "baseline": _number(parent, "score"),
                    "perfect": before,
                    "groups": blocks,
                    "rows": {},
                },
            )
            curve["rows"][method] = [score, delta, low, high, rescued, harmed]
        if not curves:
            raise ValueError(f"Only baseline for {key}")
        yield dict(zip(IDENTITY, key, strict=True), n=n, models=curves)


def build_explorer(rows, template: Path, output: Path):
    """Whitelist fields before embedding data and escape script end tags."""
    charts = list(pack(rows))
    markup = template.read_text(encoding="utf8")
    marker = "__EVIDENCE_DATA__"
    if (
        markup.count(marker) != 1
        or output.suffix != ".html"
        or output.resolve() == template.resolve()
    ):
        raise ValueError("Expected a separate HTML report with a single data placeholder")
    payload = json.dumps(
        {"metrics": METRICS, "charts": charts},
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", "\\u003c")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".html.tmp")
    temp.write_text(markup.replace(marker, payload), encoding="utf8")
    temp.replace(output)
    return len(charts)

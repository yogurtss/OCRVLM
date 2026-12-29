"""One matched comparison per input extent, dataset, cohort, reader and frozen policy."""

from __future__ import annotations

from collections import defaultdict
from math import isfinite

from .evidence_tables import MODELS, _validate_pair

# Counts include controls. Groups may share pages across cohorts and must never be pooled.
LINES = {
    "lines_726": 726, "lines_183": 183, "vis_cover": 192,
    "vis_dev": 90, "vis_reserve": 51, "followup": 736,
    "transfer": 1112, "hwdb_passage": 311, "recheck": 588, "grid_check": 441,
}
DOCUMENTS = {
    "mini": 375, "archive": 876, "public_dev": 36, "public_test": 216,
    "screen_check": 36, "screen_repeat": 32, "hme_dev": 25, "hme_check": 75, "hme_all": 100,
}
ADDITIONAL = {"paired_text": 96, "natural_blocks": 44, "natural_text": 88, "small_text": 88}
EXPECTED = LINES | DOCUMENTS | ADDITIONAL
KEY = "cohort dataset task protocol".split()
HIGHER = {"teds", "visible_rate", "hit_rate", "ar"}
LOWER = {"text_edit", "formula_edit", "cer"}
PAIR = "delta ci_low ci_high changed wins losses base_perfect rescued harmed".split()


def _matched(records, name, ref):
    """Check a paired result against the two independently reported point estimates."""
    row = records[ref, name]
    parent = records["baseline", ref]
    target = records["baseline", name]
    _validate_pair(row, parent)
    if (
        parent["perfect"] != row["base_perfect"]
        or target["perfect"] != row["perfect"]
        or target["score"] != row["score"]
        or target["metric"] != row["metric"]
    ):
        raise ValueError(f"Inconsistent reference pair for {ref} and {name}")
    lo, hi = float(row["ci_low"]), float(row["ci_high"])
    if not (isfinite(lo) and isfinite(hi) and lo <= hi):
        raise ValueError("Invalid paired interval")
    return row


def _summarize(records, name):
    raw = records["baseline", "baseline"]
    row = _matched(records, name, "baseline")
    metric = row["metric"]
    if metric not in HIGHER | LOWER or int(row.get("dropped", 0)) != 0:
        raise ValueError("Expected a full miniset with a native metric")
    line = row["cohort"] in LINES
    scope = "line" if line else row["scope"]
    policy = name if line else row["policy"]
    if line and row.get("direct") not in {"0", "1"}:
        raise ValueError("Missing grid provenance")
    if row["cohort"] == "grid_check" and row["direct"] != "1":
        raise ValueError("Expected a direct grid comparison")
    if scope == "line":
        previous = "cover_lines"
    elif row["cohort"] in DOCUMENTS and row["model"] != "ovis":
        previous = "document_fusion"
    else:
        previous = ""
    out = {k: row[k] for k in (*KEY, "model", "n", "groups", "metric")}
    out.update(
        scope=scope, method=policy, direction="up" if metric in HIGHER else "down",
        execution=("direct" if row["direct"] == "1" else "replay") if line else "review",
        chars=row.get("chars", ""), spans=row.get("spans", ""), pages=row.get("pages", ""),
        baseline=raw["score"], previous_method=previous, score=row["score"],
        perfect=row["perfect"], **{k: row[k] for k in PAIR},
    )
    other = {"previous": previous}
    if line:
        other.update(whole="span_whole", pp6="ctc_only")
        if name == "spanning_fields":
            other["single"] = "spanning_line"
    if previous == "document_fusion" and scope == "table":
        other["frame"] = "document_fusion_frame"
    for label, ref in other.items():
        if ref:
            match = _matched(records, name, ref)
            out[label] = records["baseline", ref]["score"]
            out.update({f"vs_{label}_{key}": match[key] for key in PAIR})
    return out


def comparisons(rows, *, complete=True):
    """Retain native score signs and paired CIs. Never impute an unavailable comparison."""
    groups = defaultdict(lambda: defaultdict(dict))
    candidates = {"baseline", "cover_lines", "document_fusion", "document_fusion_frame",
                  "span_whole", "ctc_only", "spanning_line", "spanning_fields", "review"}
    for row in rows:
        cohort = row["cohort"]
        if cohort not in EXPECTED:
            raise ValueError(f"Unexpected cohort {cohort}")
        pair = row["reference"], row["method"]
        if not set(pair) <= candidates:
            continue
        records = groups[tuple(row[k] for k in KEY)][row["model"]]
        if pair in records:
            raise ValueError(f"Duplicate score in {cohort}: {pair}")
        records[pair] = dict(row, score=row[row["metric"]])

    totals = defaultdict(int)
    output = []
    for key, by_model in groups.items():
        if set(by_model) != set(MODELS):
            raise ValueError(f"Missing or unexpected reader in {key}")
        cohort = key[0]
        targets = ("spanning_line", "spanning_fields") if cohort in LINES else ("review",)
        common = set()
        try:
            for model in MODELS:
                for target in targets:
                    row = _summarize(by_model[model], target)
                    common.add(tuple(row[k] for k in ("n", "groups", "metric", "chars",
                                                       "spans", "pages", "scope")))
                    output.append(row)
        except KeyError as error:
            raise ValueError(f"Incomplete paired scores for {key}: {error}") from error
        if len(common) != 1:
            raise ValueError(f"Different model denominators in {key}")
        totals[cohort] += int(row["n"])
    expected = EXPECTED if complete else {k: EXPECTED[k] for k in totals}
    if not output or totals != expected:
        raise ValueError(f"Miniset coverage differs: {dict(totals)}")
    return output

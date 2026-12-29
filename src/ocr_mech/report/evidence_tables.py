"""Publish compact aggregate OCR tables while retaining the native metric directions."""

from __future__ import annotations

import csv
from collections import defaultdict
from math import isclose, isfinite
from pathlib import Path

MODELS = ("paddle18", "paddle16", "ovis")
LINE_METHODS = (
    "baseline cover_lines span_fusion span_whole cover_native ctc_only longest_raw "
    "center_prompt evidence_lines checked_fields edge_window isolated_line isolated_checked "
    "horizontal_always center_read center_isolated center_both clipped_line clipped_both "
    "ruled_line ruled_both line_prefilter filtered_fields "
    "grid_line grid_fields spanning_line spanning_fields periodic_line periodic_fields "
    "either_rule_line either_rule_fields two_weak_line two_weak_fields"
).split()
DOCUMENT_METHODS = (
    "baseline cover_lines view_fusion document_fusion document_fusion_frame "
    "document_evidence document_guard "
    "document_extent paragraph_coverage paragraph_prefix paragraph_rows printed_agreement formula_phase "
    "take_alternate grid_medoid primary_only no_stop_test "
    "edge_only drop_text drop_pixels shorter_grid edge_extent paragraph_scope coverage_only review "
    "revised block_check local_first spaced_check printed_first distributed "
    "phase_center phase_up phase_down phase_left phase_right phase_medoid phase_majority"
).split()
ID_COLUMNS = "cohort dataset task protocol model n groups reference method".split()
OUTCOMES = (
    "metric score delta ci_low ci_high wins losses base_perfect perfect rescued harmed changed"
).split()
LINE_COLUMNS = (
    "chars edits cr insertions deletions substitutions all_insertions char_accuracy precision "
    "recall f1 letters_edits letters_total nfkc_edits format_changes over_half capped_edits "
    "net_edits_saved saved_drop_best_group groups_improved groups_worse "
    "aligned_source aligned_corrected prior_to_source source_to_prior source_lost dropped "
    "direct masked_before grid_veto unmasked_differences direct_differences"
).split()
DOCUMENT_COLUMNS = (
    "teds_s table_edit hits visible spans both prior_only chars edits body_exact body_size "
    "body_edits tags_correct labelled tag_changes style_only shortfall excess expanded retried "
    "scope policy review_added review_edge review_spelling"
).split()


def read_csv(paths):
    for path in paths:
        with Path(path).open(encoding="utf8", newline="") as file:
            reader = csv.DictReader(file)
            if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
                raise ValueError(f"Invalid CSV header in {path}")
            seen = False
            for row in reader:
                if None in row or None in row.values():
                    raise ValueError(f"Malformed CSV in {path}")
                seen = True
                yield row
            if not seen:
                raise ValueError(f"Empty results in {path}")


def _validate_pair(row, parent):
    if any(row.get(k) != parent.get(k) for k in ("metric", "n", "groups", "chars", "dropped")):
        raise ValueError("Methods used different denominators")
    n = int(row["n"])
    score, previous = float(row["score"]), float(parent["score"])
    if n < 1 or not all(isfinite(v) for v in (score, previous)):
        raise ValueError("Missing or invalid outcome")
    if not isclose(score - previous, float(row["delta"]), abs_tol=1e-10):
        raise ValueError("Reported change does not follow native score direction")
    if row["metric"] in {"ar", "cer"} and row.get("chars") and row.get("edits"):
        error = int(row["edits"]) / int(row["chars"])
        expected = error if row["metric"] == "cer" else 1 - error
        if not isclose(expected, score, abs_tol=1e-10):
            raise ValueError("Raw character count does not reconstruct line score")
    if int(row["base_perfect"]) + int(row["rescued"]) - int(row["harmed"]) != int(row["perfect"]):
        raise ValueError("Inconsistent exact-match transitions")
    for a, b in (("wins", "losses"), ("rescued", "harmed")):
        if min(int(row[a]), int(row[b])) < 0 or int(row[a]) + int(row[b]) > n:
            raise ValueError("Invalid paired changes")
    if int(row["harmed"]) > int(row["base_perfect"]) or (
        int(row["rescued"]) + int(row["base_perfect"]) > n
    ):
        raise ValueError("Impossible exact-match transitions")
    if row.get("direct"):
        if row["direct"] not in ("0", "1") or (
            (row["direct"] == "1") != bool(row["direct_differences"])
        ):
            raise ValueError("Missing or misleading direct comparison")
        if not 0 <= int(row["grid_veto"]) <= int(row["masked_before"]) <= n:
            raise ValueError("Impossible grid decision counts")


def supplement_documents(rows, extra_tables):
    """Merge independently scored document controls, rejecting conflicting aggregates."""
    combined = {}
    protocols = defaultdict(set)
    known = set()
    outcomes = set(OUTCOMES + DOCUMENT_COLUMNS + ["pages", "n", "groups"])
    for index, table in enumerate([rows, *extra_tables]):
        keys = set()
        implicit = set()
        for row in table:
            if row["reference"] != "baseline" or row["method"] not in DOCUMENT_METHODS:
                continue
            part = tuple(row[k] for k in ("cohort", "dataset", "task", "model"))
            protocol = row.get("protocol")
            if not protocol:
                # The separate paragraph retry report omits protocol. Require exactly one
                # existing protocol and a matching baseline for every such group in this file.
                if (
                    not index or row["metric"] != "text_edit"
                    or row["task"] != "text" or len(protocols[part]) != 1
                ):
                    raise ValueError(f"Cannot identify document protocol for {part}")
                protocol = next(iter(protocols[part]))
                row = dict(row, protocol=protocol)
                implicit.add((*part, protocol, "baseline"))
            key = (*part, protocol, row["method"])
            if key in keys:
                raise ValueError(f"Duplicate score within a single table for {key}")
            keys.add(key)
            if key not in combined:
                combined[key] = row
            else:
                other = combined[key]
                fields = outcomes | {row["metric"]}
                for k in fields:
                    a, b = other.get(k, ""), row.get(k, "")
                    if a and b and a != b:
                        raise ValueError(f"Conflicting {k} in paired document scores for {key}")
                combined[key] = {**other, **{k: v for k, v in row.items() if v}}
        if not keys:
            raise ValueError("Table lacks any document result")
        if not implicit <= keys or any(key not in known for key in implicit):
            raise ValueError("Implicit protocol needs a matching baseline in both tables")
        for key in keys:
            protocols[key[:4]].add(key[4])
        known = set(combined)
    return combined.values()


def native(rows, kind):
    """Select fixed references, check matched denominators and omit sample-level information."""
    if kind not in {"lines", "documents"}:
        raise ValueError(kind)
    methods = LINE_METHODS if kind == "lines" else DOCUMENT_METHODS
    columns = ID_COLUMNS + OUTCOMES + (LINE_COLUMNS if kind == "lines" else DOCUMENT_COLUMNS)
    groups = defaultdict(dict)
    # Some archived controls were only implemented for Paddle. Preserve
    # genuine observations, and never synthesize a missing score.
    older = (
        {"cover_lines", "view_fusion", "document_fusion", "document_fusion_frame"}
        if kind == "documents" else set()
    )
    for row in rows:
        if row["reference"] != "baseline" or row["method"] not in methods:
            continue
        row = {**row, "score": row[row["metric"]]}
        key = tuple(row[k] for k in ("cohort", "dataset", "task", "protocol"))
        group = groups[key]
        index = row["model"], row["method"]
        if index in group:
            raise ValueError(f"Duplicate native metric {key} {index}")
        group[index] = {k: row.get(k, "") for k in columns}
    if not groups:
        raise ValueError("No native scores")
    for key, table in groups.items():
        rosters = [set(method for m, method in table if model == m) for model in MODELS]
        if not all(s - older == rosters[0] - older and "baseline" in s for s in rosters):
            raise ValueError(f"Incomplete model or method coverage for {key}")
        if {k[0] for k in table} != set(MODELS):
            raise ValueError("Unexpected model in input")
        for model in MODELS:
            parent = table[model, "baseline"]
            common = ("n", "groups", "metric", "chars", "dropped")
            if any(
                table[m, "baseline"].get(k) != parent.get(k) for m in MODELS for k in common
            ):
                raise ValueError("Model coverage differs")
            for method in methods:
                if (model, method) in table:
                    row = table[model, method]
                    _validate_pair(row, parent)
                    yield row


def write_table(rows, output):
    rows = list(rows)
    if not rows:
        raise ValueError("No rows to write")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    dest = Path(output)
    dest.parent.mkdir(exist_ok=True, parents=True)
    temp = dest.with_suffix(dest.suffix + ".tmp")
    with temp.open("w", encoding="utf8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(dest)
    return len(rows)

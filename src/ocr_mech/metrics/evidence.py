"""Paired stress tests for line ownership, local transcription and punctuation."""

from __future__ import annotations

import unicodedata
from collections import defaultdict
from functools import lru_cache

from ..interventions.line_scope import letters, reconcile
from ..interventions.scoped_fusion import width_selection
from ..interventions.span_fusion import lattice
from .behavior import distance
from .dataset_scores import CASIA, VIS, compare, evaluate, line_counts
from .faithful import transitions
from .mini_cases import LOCAL, evaluate_cases
from .public_mini import formula_parts


def _width(base, item, margin):
    if not item.get("scores"):
        return item["pred"]
    masks = lattice(base, item["line_read"], item["regions"])
    selected = width_selection(base, item, margin)
    return masks[selected]


def ablate(base, cover, scope, margin):
    """All controls use only logged predictions. Preserve every original sample."""
    if not (base.keys() == cover.keys() == scope.keys()):
        raise ValueError("Mismatched line predictions")
    out = defaultdict(dict)
    for k, original in base.items():
        old = original["pred"]
        previous, new = cover[k], scope[k]
        y = new["pred"]
        ctc = new.get("line_read")
        action = new.get("route") == "scope"
        start = new.get("compacted", old)
        pre_width = y
        if new.get("route") == "width":
            masks = lattice(start, ctc, new["regions"])
            if masks[new["selected"]] != y:
                raise ValueError("Failed to reconstruct the width decision")
            pre_width = masks[new["before_width"]]
        prior = previous["pred"]
        naive = reconcile(old, ctc, ctc) if ctc and len(ctc) <= 144 else None
        lines = old.splitlines() or [old]
        first = lines[0] if len(lines) > 1 else old
        longest = max(lines, key=lambda s: len(letters(s))) if len(lines) > 1 else old
        no_spaces = y
        if new.get("compacted") is not None:
            no_spaces = old
        if action:
            aligned = reconcile(old, ctc, new["scope"]["isolated"])
            if not aligned:
                raise ValueError("Extent replay failed")
            no_spaces = aligned[0]
        # A common reader and the same previous predictions for all three shortcuts.
        for name, text in {
            "longest_raw": longest,
            "first_line": first if first != old else prior,
            "longest_line": longest if longest != old else prior,
            "unmasked_window": naive[0] if naive else prior,
            "scope_only": y if action else old,
            "scope_cover": y if action else prior,
            "cover_width": _width(old, previous, margin),
            "without_width": pre_width,
            "without_spacing": no_spaces,
            "reject_scope": old if action else y,
        }.items():
            out[name][k] = {"pred": text}
    return dict(out)


def isolation_controls(systems):
    """The audit and the fast implementation see the same baseline and masked reading."""
    from ..interventions.isolated_line import shorter

    if "direct_mask" not in systems:
        return {}
    references = {
        "isolated_line": "baseline",
        "isolated_cover": "cover_lines",
        "isolated_checked": "checked_fields",
        "isolated_primary": "evidence_lines",
    }
    out = defaultdict(dict)
    for k, original in systems["baseline"].items():
        old = original["pred"]
        candidate = systems["direct_mask"][k]["pred"]
        take = not original["at_limit"] and shorter(old, candidate)
        for key, fallback in references.items():
            if fallback in systems:
                out[key][k] = dict(pred=candidate if take else systems[fallback][k]["pred"])
        if "checked_fields" in systems:
            fallback = systems["checked_fields"][k]["pred"]
            for branch in ("direct_mask", "edge_window"):
                if branch in systems:
                    read = systems[branch][k]["pred"]
                    out[branch + "_checked"][k] = dict(pred=read if read != old else fallback)
    return dict(out)


def center_controls(systems, center):
    """Compare geometry, length, and fallback independently on identical decoded traces."""
    from ..interventions.center_strip import shortening_or_retry

    out = defaultdict(dict)
    for k, original in systems["baseline"].items():
        base, capped = original["pred"], original["at_limit"]
        if "ctc_only" in systems:
            out["limit_ctc"][k] = systems["ctc_only"][k] if capped else original
        if center is None:
            continue
        record = center[k]
        y = record["pred"]
        for key in ("horizontal", "masked"):
            candidate = record.get(key, base)
            take = candidate != base and shortening_or_retry(base, candidate, capped)
            out[key + "_always"][k] = dict(pred=candidate)
            out[key + "_length"][k] = dict(pred=candidate if take else base)
        if out["masked_length"][k]["pred"] != y:
            raise ValueError(f"Wrong center trace for {k}")
        out["center_limit"][k] = dict(pred=y if capped else base)
        if "isolated_line" in systems:
            out["isolated_retry"][k] = record if capped else systems["isolated_line"][k]
        for name, back in (
            ("center_cover", "cover_lines"),
            ("center_checked", "checked_fields"),
            ("center_isolated", "isolated_line"),
            ("center_both", "isolated_checked"),
        ):
            if back in systems:
                out[name][k] = record if (y != base or capped) else systems[back][k]
        if "center_isolated" in out:
            proposal = out["center_isolated"][k]
            a, b = letters(base), letters(proposal["pred"])
            accept = proposal["pred"] != base and (
                capped or a[:2] != b[:2] or a[-2:] != b[-2:]
            )
            out["ends_only"][k] = proposal if accept else original
            if "checked_fields" in systems:
                out["ends_checked"][k] = proposal if accept else systems["checked_fields"][k]
    out.pop("masked_length", None)
    if center is not None:
        out["center_read"] = center
    return dict(out)


@lru_cache(maxsize=65536)
def _edit(gt, pred):
    return distance(gt, pred)


def _line_diagnostics(rows, before, after):
    """Raw edits drive the reported score. Other views diagnose how it changed."""
    totals = defaultdict(int)
    effects = defaultdict(int)
    for row in rows:
        key, gt = row["sample_id"], row["gt"]
        a, b = before[key]["pred"], after[key]["pred"]
        old = line_counts(gt, a)
        new = line_counts(gt, b)
        totals["deletions"] += new[3] + new[0] - new[1]
        totals["substitutions"] += new[2] - 2 * new[3] - new[0] + new[1]
        totals["all_insertions"] += new[3]
        totals["capped_edits"] += min(new[2], new[0])
        totals["over_half"] += int(new[2] * 2 > new[0])
        totals["letters_edits"] += _edit(letters(gt), letters(b))
        totals["letters_total"] += len(letters(gt))
        totals["nfkc_edits"] += _edit(
            unicodedata.normalize("NFKC", gt), unicodedata.normalize("NFKC", b)
        )
        totals["format_changes"] += int(a != b and letters(a) == letters(b))
        effects[row["group_id"]] += old[2] - new[2]
    totals["net_edits_saved"] = sum(effects.values())
    totals["saved_drop_best_group"] = sum(effects.values()) - max(0, max(effects.values()))
    totals["groups_improved"] = sum(x > 0 for x in effects.values())
    totals["groups_worse"] = sum(x < 0 for x in effects.values())
    return dict(totals)


def grid_controls(base, reviewed, margin):
    """Change only the final validation rule. Keep all primary edits and refusals."""
    from ..interventions.document_guard import reject_switch

    if base.keys() != reviewed.keys():
        raise ValueError("Document control has missing rows")
    out = defaultdict(dict)
    for key, row in reviewed.items():
        old = base[key]["pred"]
        primary = old if row.get("grid_attempt") else row["pred"]
        alt = row.get("alternate", primary)
        gains = row.get("preferences")
        two = bool(gains and sum(gains[:2]) > margin)
        votes = bool(gains and min(gains[1:]) > 0)
        if (alt if votes and sum(gains) > margin else primary) != row["pred"]:
            raise ValueError("Inconsistent document decision")
        risk = (
            reject_switch(base[key]["task"], old, row["pred"]) if row.get("route") == "grid" else ""
        )
        for name, text in {
            "document_guard": old if risk else row["pred"],
            "all_three": alt if votes and gains[0] > 0 and sum(gains) > margin else primary,
            "primary_only": primary,
            "take_alternate": alt,
            "two_grids": alt if two else primary,
            "agreement_only": alt if votes else primary,
        }.items():
            out[name][key] = {"pred": text}
    return dict(out)


def formula_diagnostics(rows, before, after):
    counts = defaultdict(int)
    for r in rows:
        k = r["sample_id"]
        gt, tag = formula_parts(r["gt"])
        old, old_tag = formula_parts(before[k]["pred"])
        new, new_tag = formula_parts(after[k]["pred"])
        counts["body_exact"] += int(new == gt)
        counts["body_rescued"] += int(old != gt and new == gt)
        counts["body_harmed"] += int(old == gt and new != gt)
        counts["body_edits"] += distance(gt, new)
        counts["body_size"] += len(gt)
        counts["labelled"] += int(bool(tag))
        counts["tags_correct"] += int(bool(tag) and tag == new_tag)
        counts["tag_changes"] += int(old_tag != new_tag)
        counts["style_only"] += int(
            old == new and old_tag == new_tag and before[k]["pred"] != after[k]["pred"]
        )
    return dict(counts)


def measure(rows, systems, pair, comparisons):
    """Score a single dataset and task. CI is in native units, using matched groups."""
    evaluator = evaluate_cases if rows[0]["source"] in LOCAL else evaluate
    scored = {name: evaluator(rows, records, pair) for name, records in systems.items()}
    for ref, name, interval in comparisons:
        a, b = systems[ref], systems[name]
        changed = sum(a[r["sample_id"]]["pred"] != b[r["sample_id"]]["pred"] for r in rows)
        result = compare(scored[ref], scored[name], interval=interval)
        if result["dataset"] in {VIS, CASIA}:
            result.update(_line_diagnostics(rows, a, b))
        if result["task"] == "formula":
            result.update(formula_diagnostics(rows, a, b))
        if result["dataset"] == VIS:
            counts = transitions([r for r in rows if r.get("spans")], a, b)
            counts.pop("transitions", None)
            result.update(counts)
        yield dict(reference=ref, method=name, changed=changed, **result)

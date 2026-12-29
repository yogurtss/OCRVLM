"""Paired attribution of the clipping veto and its effects on intact second lines."""

from __future__ import annotations

import hashlib
from collections import defaultdict

from PIL import Image

from ..interventions.border_ink import border_ratio, changed_boundary
from ..interventions.line_scope import Band, letters
from .behavior import distance
from .dataset_scores import paired_ci
from .stop_probe import extra_match


def replay(root, rows, systems, center, window):
    """Veto only edits made by the single-model component, before any auxiliary fallback."""
    before, single = systems["baseline"], systems["center_isolated"]
    out = defaultdict(dict)
    for r in rows:
        k = r["sample_id"]
        prev, edit = before[k], single[k]
        a, b = prev["pred"], edit["pred"]
        acceptance = None
        if a != b:
            if center[k]["pred"] == b:
                source = center[k]
            else:
                source = window[k]
                if source.get("direct_mask") != b or center[k]["pred"] != a or prev["at_limit"]:
                    raise ValueError("Mismatched masked proposal")
            with Image.open(root / r["image"]) as im:
                if hashlib.sha256(im.convert("RGB").tobytes()).hexdigest() != r["pixel_sha256"]:
                    raise ValueError("Pixels changed after mask audit")
                value, _ = border_ratio(im, Band(**source["band"]))
            ends = changed_boundary(a, b, prev["at_limit"])
            acceptance = dict(
                ends_only=ends,
                ink_only=value >= 0.25,
                clipped_line=ends and value >= 0.25,
                clipped_lenient=ends and value >= 0.125,
                clipped_strict=ends and value >= 0.5,
            )
        for name in ("ends_only", "ink_only", "clipped_line", "clipped_lenient", "clipped_strict"):
            out[name][k] = edit if acceptance is None or acceptance[name] else prev
        if "center_both" in systems:
            hybrid = systems["center_both"][k]
            if acceptance is not None and hybrid["pred"] != b:
                raise ValueError("Auxiliary fallback overwrote a mask proposal")
            out["clipped_both"][k] = (
                hybrid if acceptance is None or acceptance["clipped_line"] else prev
            )
    return dict(out)


def compare_lines(rows, outputs):
    """Measure additional losses of a whole line, and CER on alphanumeric content only."""

    def collect(records):
        total = []
        for r in rows:
            pred = records[r["sample_id"]]["pred"]
            a, b = r["meta"]["first"], r["meta"]["second"]
            ref = letters(r["gt"])
            total.append(
                (
                    r["group_id"],
                    len(ref),
                    distance(ref, letters(pred)),
                    extra_match(pred, b, a),
                    extra_match(pred, a, b),
                    pred,
                )
            )
        return total

    old = collect(outputs["baseline"])
    for method, records in outputs.items():
        now = collect(records)
        before = [(g, e, n) for g, n, e, *_ in old]
        after = [(g, e, n) for g, n, e, *_ in now]
        low, high = paired_ci(before, after)
        chars = sum(n for _, n, *_ in old)
        saved = sum(x[2] - y[2] for x, y in zip(old, now, strict=True))
        both = [a and b for _, _, _, a, b, _ in now]
        had = [a and b for _, _, _, a, b, _ in old]
        yield dict(
            method=method,
            n=len(rows),
            groups=len(set(x[0] for x in old)),
            chars=chars,
            edits=sum(x[2] for x in now),
            net_edits_saved=saved,
            delta=-saved / chars,
            ci_low=low,
            ci_high=high,
            first=sum(r[3] for r in now),
            second=sum(r[4] for r in now),
            both=sum(both),
            lost_both=sum(x and not y for x, y in zip(had, both, strict=True)),
            lost_one=sum(w and r[3] != r[4] for w, r in zip(had, now, strict=True)),
            regained_both=sum(not x and y for x, y in zip(had, both, strict=True)),
            changed=sum(x[-1] != y[-1] for x, y in zip(old, now, strict=True)),
            wins=sum(x[2] > y[2] for x, y in zip(old, now, strict=True)),
            losses=sum(x[2] < y[2] for x, y in zip(old, now, strict=True)),
        )

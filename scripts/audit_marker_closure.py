#!/usr/bin/env python3
"""Audit per-view end markers and trace registered neighbor words inside or after the answer."""

from argparse import ArgumentParser
from collections import Counter
import csv
from pathlib import Path
import re

import probe_marked_boundaries as source
from score_line_overlap import load_ink
from score_public_mini import paired
from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.interventions import marked_boundaries as marks
from ocr_mech.interventions.line_scope import letters
from ocr_mech.metrics.behavior import distance
from ocr_mech.metrics.dataset_scores import line_counts, paired_ci
from ocr_mech.metrics.line_overlap import order
from ocr_mech.report.evidence_tables import MODELS, write_table


BATCHES = dict(val=("center", "validation"), test=("transfer", "test"),
               recheck=("recheck", "recheck"))


def decode(item, old, labels, branch):
    """Tail starts after the end tag used by the actual selection rule."""
    if item is None:
        return old, None, "", Counter()
    text, forced = item["pred"], branch == "forced"
    body = marks.extract(text, labels, forced=forced)
    selected = body or old
    start = text if forced else text.partition(labels[0])[2]
    tail = start.partition(labels[1])[2] if body else ""
    return selected, body, tail, Counter(
        eligible=1, read_start=labels[0] in text, read_end=labels[1] in text,
        closed=body is not None, truncated=item["truncated"],
        capped_closed=bool(body and item["truncated"]), extra_text=bool(letters(tail)),
    )


def link_counts(truth, prior, after, body, tail, index, links, labels):
    """Use the same registered pairs and four-character uniqueness rule for every branch."""
    total = Counter()
    if index not in links or labels[index] != truth:
        raise ValueError("Inconsistent registered target")
    for side, pair in links[index].items():
        donor, control = labels[pair["donor"]], labels[pair["control"]]
        a = order(prior, truth, donor, control, side)
        b = order(after, truth, donor, control, side)
        c = order(tail, truth, donor, control, side)
        total.update(
            links=1, raw_target=a["target"], raw_neighbor=a["donor"], raw_control=a["control"],
            target=b["target"], neighbor=b["donor"], control=b["control"],
            lost_target=a["target"] and not b["target"],
            gained_target=b["target"] and not a["target"],
            closed_links=body is not None, neighbor_inside=body is not None and b["donor"],
            neighbor_after=c["donor"], neighbor_tail_only=c["donor"] and not b["donor"],
            control_after=c["control"], lost_neighbor=a["donor"] and not b["donor"],
            added_neighbor=b["donor"] and not a["donor"],
        )
    return total


def retain(old, selected):
    """Use tags to identify different content. Preserve formatting when only that differs."""
    if letters(old) == letters(selected) or re.search(r"\[[0-9]+\]", selected):
        return old
    return selected


def summarize(rows, baseline, readings, labels, registration, branch, view):
    method = branch + "_" + view
    total = Counter()
    chosen, retained = [], []
    for row in rows:
        key, truth = row["sample_id"], row["gt"]
        original = baseline[key]
        old = original["pred"]
        record = readings.get(key)
        item = record[branch][view] if record else None
        text, body, tail, markers = decode(item, old, labels, branch)
        if text != marks.controls(original, record or {}, labels)[method]:
            raise ValueError("Transcript differs from original gate")
        total.update(markers)
        before, after = (line_counts(truth, s)[2] for s in (old, text))
        a, b = (distance(letters(truth), letters(s)) for s in (old, text))
        safe = retain(old, text)
        residual = before if safe == old else after
        group = row["group_id"]
        chosen.append((group, after, len(truth)))
        retained.append((group, residual, len(truth)))
        total.update(
            n=1, changed=old != text, wins=after < before, losses=after > before,
            chars=len(truth), edits=after, retained_edits=residual,
            harmed_format=before == 0 and after > 0 and letters(old) == letters(text),
            internal_number=body is not None and bool(re.search(r"\[[0-9]+\]", body)),
            retained_changed=safe != old, retained_wins=residual < before,
            retained_losses=residual > before, retained_saved=before - residual,
            retained_harmed=before == 0 and residual > 0,
            retained_rescued=before > 0 and residual == 0,
            harmed=not before and after > 0, rescued=before > 0 and not after,
            saved=before - after, content_saved=a - b, changed_content=letters(old) != letters(text),
            only_format=old != text and letters(old) == letters(text),
            closed_wrong=body is not None and after > 0,
            closed_content_wrong=body is not None and b > 0,
        )
        if registration is not None:
            total.update(link_counts(truth, old, text, body, tail, row["meta"]["row_index"],
                                     *registration))
    if total["eligible"] != len(readings) or total["changed"] > total["closed"]:
        raise ValueError("Eligibility or closure mismatch")
    lo, hi = paired_ci(chosen, retained)
    return dict(
        method=method, **total, retained_cer=total["retained_edits"] / total["chars"],
        cer_difference=(total["retained_edits"] - total["edits"]) / total["chars"],
        cer_low=lo, cer_high=hi,
        false_ends=total["read_end"] if view in ("blank", "start") else 0,
        false_closures=total["closed"] if view in ("blank", "start") else 0,
    )


def audit(args, batch, inputs):
    matrix, split = BATCHES[batch]
    folder = args.root / ("markers-" + batch)
    meta, source_table = folder / "inputs.json", folder / "effects.csv"
    inputs[str(meta)], inputs[str(source_table)] = digest(meta), digest(source_table)
    receipts = read(meta)

    def checked(path):
        inputs[str(path)] = digest(path)
        if receipts[str(path)] != inputs[str(path)]:
            raise ValueError("Changed marker or baseline file")
        return path

    original = {}
    with source_table.open() as stream:
        for r in csv.DictReader(stream):
            if r["reference"] == "baseline":
                key = (r["suite"], r["model"], r["method"])
                if key in original:
                    raise ValueError("Repeated comparison")
                original[key] = r
    path = args.validation if split == "validation" else args.test
    inputs[str(path)] = digest(path)
    registration = load_ink(args.root / "alignment", split, path, inputs)
    labels = list(source.tagged_lines.tags("47" if batch == "val" else "38"))
    for suite in source.SOURCES[matrix][1]:
        directory = args.root / matrix / suite
        rows = read_rows(checked(directory / "manifest.jsonl"))
        ink = registration if suite.startswith("hwdb") else None
        for model in MODELS:
            base = paired(checked(directory / model / "baseline.jsonl"), rows)
            readings = {}
            for row in rows:
                k = row["sample_id"]
                path = folder / suite / model / (k + ".json")
                if str(path) not in receipts:
                    continue
                item = read(checked(path))
                protocol = item["protocol"]
                if (protocol["pixels"] != row["pixel_sha256"] or protocol["labels"] != labels
                        or protocol["driver"] != digest(source.__file__)):
                    raise ValueError("Changed line identity or rule")
                readings[k] = item["readings"]
            for branch in ("native", "forced"):
                for view in marks.VIEWS:
                    values = summarize(rows, base, readings, labels, ink, branch, view)
                    prior = original[suite, model, values["method"]]
                    for key in ("n", "eligible", "changed", "wins", "losses", "harmed", "rescued",
                                "net_edits_saved"):
                        if int(prior[key]) != values["saved" if key == "net_edits_saved" else key]:
                            raise ValueError(f"Unmatched {key} for {suite} {model} {branch} {view}")
                    if branch == "forced" and view == "both":
                        if (values["closed"] != int(prior["marker_closed"])
                                or values["truncated"] != int(prior["marker_caps"])):
                            raise ValueError("Forced two-tag totals differ")
                    yield dict(batch=batch, suite=suite, model=model, **values)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--validation", type=Path, default=Path("runs/single_vlm/validation.parquet"))
    cli.add_argument("--test", type=Path, default=Path("runs/tri_audit/casia-test.parquet"))
    cli.add_argument("--batches", nargs="+", choices=tuple(BATCHES), default=list(BATCHES))
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if len(set(args.batches)) != len(args.batches):
        cli.error("Repeated batch")
    files = {str(f): digest(f) for f in (__file__, source.__file__, marks.__file__)}
    data = [item for group in args.batches for item in audit(args, group, files)]
    print(write_table(data, args.output), "verified comparisons")
    save(args.output.with_suffix(".inputs.json"), dict(inputs=files, output=digest(args.output)))

#!/usr/bin/env python3
"""Validate a single selective gap read and report literal-word formatting separately."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import torch

import probe_word_controls as controls
from run_hncd_config import load_config
import score_word_support as prior
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, read, save
from ocr_mech.interventions import word_literal, word_support, word_views
from ocr_mech.metrics.word_repair import differences
from ocr_mech.report.evidence_tables import MODELS, write_table


METHODS = (
    "raw", "pp6", "separated", "confirmed", "confirmed_insert", "support_four",
    "single_ctc", "support_ctc", "gap_ctc", "gap_once",
)


def combine(outputs, raw, original_gap, single, triggered):
    """Never change the selection logic using a wrapper stripped after the fact."""
    if triggered != (single is not None):
        raise ValueError("Selective gap result unavailable or unnecessary")
    if word_literal.decide(raw, outputs["pp6"], original_gap) != outputs["gap_ctc"]:
        raise ValueError("Disagreement with the five-view policy")
    corrected = dict(outputs, gap_once=word_literal.decide(raw, outputs["pp6"], single))
    decisions = {method: corrected[method] for method in METHODS}
    for key in METHODS:
        decisions["literal_" + key] = word_literal.literal(decisions[key])
    observed = dict(
        triggered=int(triggered),
        gap_changed=int(triggered and (
            word_views.compact(single["pred"]) != word_views.compact(original_gap["pred"])
            or single["truncated"] != original_gap["truncated"]
        )),
        choice_changed=int(corrected["gap_once"] != outputs["gap_ctc"]),
    )
    return decisions, observed


def summarize(rows, records):
    if len(rows) != len(records) or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Need unique complete word comparisons")
    kinds = sorted({r["kind"] for r in rows})
    for kind in ["all", *kinds] if len(kinds) > 1 else ["all"]:
        indices = [i for i, row in enumerate(rows) if kind == "all" or row["kind"] == kind]
        subset = [rows[i] for i in indices]
        data = [records[i][0] for i in indices]
        counts = {k: sum(records[i][1][k] for i in indices) for k in records[0][1]}
        for method in METHODS:
            literal = "literal_" + method
            stripped = sum(item[method] != item[literal] for item in data)
            comparisons = [(method, "raw"), (literal, method)]
            if method != "raw":
                comparisons.extend([(literal, "literal_raw"), (literal, "raw")])
            if method == "gap_once":
                comparisons.extend((method, ref) for ref in ("gap_ctc", "support_ctc", "single_ctc"))
            for decision, ref in comparisons:
                yield dict(
                    kind=kind, **counts, stripped=stripped if decision == literal else 0,
                    **differences(subset, data, ref, decision),
                )


def evaluate(cfg, args, model, inputs):
    ctx = None
    bench = Path(cfg["bench_root"])
    for suite in args.suites:
        rows = controls.manifest(bench, suite)
        controls_read = prior.systems(cfg, args.root, model, suite, rows, inputs)
        records = []
        for row, (outputs, flags) in zip(rows, controls_read, strict=True):
            name = row["sample_id"] + ".json"
            src = args.root / suite / model / name
            original = read(src)
            if original["protocol"]["device"] != args.device:
                raise ValueError(f"Expected {args.device} in the original observations")
            current = original["item"]
            triggered = bool(flags["gap_ctc"])
            gap = None
            if triggered:
                path = args.output / suite / model / name
                sig = dict(
                    original=inputs[str(src)], driver=digest(__file__),
                    extra=inputs[str(args.root / suite / "pp6" / name)],
                    policy=digest(word_literal.__file__), eligibility=digest(word_support.__file__),
                    device=args.device,
                )
                if not args.cached and not path.exists():
                    if ctx is None:
                        ctx = line_context(cfg["models"][model], cfg["runtime"], args.device)
                        if ctx.model.training or any(p.requires_grad for p in ctx.model.parameters()):
                            raise ValueError("Expected a frozen recognizer")
                    image = controls.load_image(bench, row)
                    save(path, dict(protocol=sig, item=word_literal.read_gap(ctx, image)))
                obj = read(path)
                if obj["protocol"] != sig:
                    raise ValueError(f"Stale or incompatible single gap read {path}")
                inputs[str(path)] = digest(path)
                gap = obj["item"]
            records.append(combine(outputs, current["raw"], current["gap"], gap, triggered))
        for report in summarize(rows, records):
            yield dict(model=model, suite=suite, **report)
        print(model, suite, len(records), "words", sum(y["triggered"] for _, y in records), "gaps",
              flush=True)
    del ctx
    gc.collect()
    if args.device.startswith("cuda") and not args.cached:
        torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--models", choices=MODELS, default=MODELS, nargs="+")
    p.add_argument("--suites", choices=controls.SUITES, default=controls.SUITES, nargs="+")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--cached", action="store_true")
    args = p.parse_args()
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    inputs = dict(
        driver=digest(__file__), parent=digest(prior.__file__),
        literal=digest(word_literal.__file__), support=digest(word_support.__file__),
    )
    table = (r for m in args.models for r in evaluate(cfg, args, m, inputs))
    out = args.output / "effects.csv"
    print(write_table(table, out), "comparisons")
    save(out.with_suffix(".inputs.json"), dict(inputs=inputs, output=digest(out)))


if __name__ == "__main__":
    main()

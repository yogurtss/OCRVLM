"""Measure the contribution of the edit scope with fixed frozen readers and no labels.

Compare choosing one of two entire transcripts against selecting one bounded
change. All image reads and proposal generation precede any reference scoring.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import Counter
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from score_lines import controls
from score_public_mini import paired

from ocr_mech.adapters.ctc import LineCTC, path_log_probs
from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.interventions.line_evidence import anchor_scores, select
from ocr_mech.metrics.faithful import transitions
from ocr_mech.metrics.public_mini import summarize


def compare(context, ctc, image, original, record, limit):
    """Whole CTC transcription vs original; rescore local edits through EOS as well."""
    reading = record["line_read"]
    if reading is None or original == reading:
        return dict(whole=None, edits=[])
    check, probabilities = ctc.read(image)
    if check != reading:
        raise ValueError("The CTC decoder no longer produces the recorded alternative")
    scores = path_log_probs(probabilities, ctc.alphabet, [original, reading])
    if scores[original] is None or scores[reading] is None:
        if record["edits"]:
            raise ValueError("A retained proposal lacked a full CTC alignment")
        return dict(whole=None, edits=[], skipped="CTC")
    visual = context.visual(context.prepare([image], "text"))
    c = scores[reading] - scores[original]
    replacement = dict(pred=reading, ctc=[c, c])
    swap = anchor_scores(context, visual, original, [replacement], limit, limit + 1)
    end = anchor_scores(context, visual, original, record["edits"], limit, limit + 1)
    if len(end) != len(record["edits"]):
        raise ValueError("Candidate set changed on EOS replay")
    return dict(whole=swap[0] if swap else None, edits=end)


def decisions(base, recorded, item, margin):
    def winner(options, single=False):
        if single:
            options = [dict(e, ctc=e["ctc"][:1]) for e in options]
        best = select(options, None, margin, "unbounded")
        return best["pred"] if best is not None else base

    whole = item["whole"]
    if [e["pred"] for e in item["edits"]] != [e["pred"] for e in recorded["edits"]]:
        raise ValueError("Inconsistent proposals")
    if winner(recorded["edits"]) != recorded["pred"]:
        raise ValueError("Failed to recover the primary decision")
    return {
        "whole_sum": winner([whole] if whole else []),
        "edit_eos_single": winner(item["edits"], True),
        "edit_eos": winner(item["edits"]),
        "edit_single": winner(recorded["edits"], True),
    }


def group(record):
    """Orient by the native number of divergence tokens, without using any reference."""
    lengths = {int(a < b) - int(a > b) for a, b in (e["divergent"] for e in record["edits"])}
    if not lengths:
        return "no_candidate"
    if len(lengths) > 1:
        return "mixed"
    return {1: "longer", 0: "same", -1: "shorter"}[lengths.pop()]


def audit(rows, systems):
    base = systems["baseline"]
    for tier in ("all", "longer", "same", "shorter", "mixed", "no_candidate"):
        subset = (
            rows
            if tier == "all"
            else [r for r in rows if group(systems["boundary_sum"][r["sample_id"]]) == tier]
        )
        if not subset:
            continue
        for ref in ("baseline", "whole_sum", "stop_first", "edit_eos", "edit_single"):
            a = systems[ref]
            names = list(systems) if ref == "baseline" else ["boundary_sum"]
            for name in names:
                b = systems[name]
                result = summarize(subset, a, b)
                metric = result["metrics"]["CER"]
                trans = transitions(subset, base, b)
                yield dict(
                    tier=tier,
                    ref=ref,
                    method=name,
                    n=len(subset),
                    groups=result["groups"],
                    before=metric["baseline"],
                    after=metric["method"],
                    lo=metric["ci95"][0],
                    hi=metric["ci95"][1],
                    changed=result["changes"],
                    wins=metric["wins"],
                    losses=metric["losses"],
                    correct=result["baseline_exact"],
                    rescued=result["wrong_to_correct"],
                    harmed=result["correct_to_wrong"],
                    group_upper95=result["group_harm_upper95"],
                    aligned_source=trans.get("aligned_source"),
                    prior_to_source=trans.get("prior_to_source"),
                    source_lost=trans.get("source_lost"),
                )


def dataset(folder, spec, ctx, ctc, args):
    manifest = folder.parent / "manifest.jsonl"
    rows = read_rows(manifest)
    run = read(folder / "run.json")
    if (run["model"], run["runtime"], run["methods"]["boundary_sum"]) != spec:
        raise ValueError("Mixed settings")
    if digest(manifest) != run["manifest_sha256"] or any(r["task"] != "text" for r in rows):
        raise ValueError("Expected the original handwriting manifest")
    base, current = [
        paired(folder / (key + ".jsonl"), rows) for key in ("baseline", "boundary_sum")
    ]
    identity = {key: digest(folder / (key + ".jsonl")) for key in ("baseline", "boundary_sum")}
    identity["manifest"] = digest(manifest)
    output = folder / "fusion_probe.json"
    if args.cached:
        stored = read(output)
        if identity != stored["identity"]:
            raise ValueError("Stale fusion probe")
        data = stored["results"]
    else:
        data = {}
        limit = spec[1]["max_new_tokens"]["text"]
        for row in rows:
            k = row["sample_id"]
            with Image.open(args.bench_root / row["image"]) as raw:
                data[k] = compare(ctx, ctc, raw.convert("RGB"), base[k]["pred"], current[k], limit)
        save(output, dict(identity=identity, results=data))
    if data.keys() != base.keys():
        raise ValueError("Incomplete fusion probe")
    systems = {"baseline": base, "boundary_sum": current}
    systems.update(controls({"boundary_sum": current}, run["methods"], base))
    margin = spec[2]["line"]["margin"]
    for k, item in data.items():
        for name, pred in decisions(base[k]["pred"], current[k], item, margin).items():
            systems.setdefault(name, {})[k] = dict(base[k], pred=pred)
    counts = Counter(
        "both" if e["whole"] else "skipped" if e.get("skipped") else "other" for e in data.values()
    )
    print(folder, counts, flush=True)
    return rows, systems


@torch.inference_mode()
def run(args):
    results = []
    for model in args.models:
        source = read(args.matrix / args.suites[0] / model / "run.json")
        spec = (source["model"], source["runtime"], source["methods"]["boundary_sum"])
        ctx = ctc = None
        if not args.cached:
            from ocr_mech.adapters.context_paddle import ContextPaddle

            ctx = ContextPaddle(
                spec[0]["path"], device=args.device, longest_edge=spec[1]["longest_edge"]
            )
            ctc = LineCTC(spec[2]["root"], args.device)
        all_rows = []
        all_preds = {}
        for suite in args.suites:
            rows, preds = dataset(args.matrix / suite / model, spec, ctx, ctc, args)
            all_rows.extend(rows)
            for n, p in preds.items():
                target = all_preds.setdefault(n, {})
                if target.keys() & p.keys():
                    raise ValueError("Repeated sample ID")
                target.update(p)
            results.extend(dict(model=model, suite=suite, **r) for r in audit(rows, preds))
        if len(args.suites) > 1:
            # Explicitly descriptive. Shared VisCGEC document IDs stay in one bootstrap group.
            results.extend(
                dict(model=model, suite="+".join(args.suites), **r)
                for r in audit(all_rows, all_preds)
            )
        del ctx, ctc
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        for r in results:
            writer.writerow({k: round(v, 9) if isinstance(v, float) else v for k, v in r.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    parser.add_argument(
        "--bench-root", type=Path, default=os.getenv("OCR_BENCH_ROOT", "data/benchmarks")
    )
    parser.add_argument("--models", nargs="+", default=["paddle18", "paddle16"])
    parser.add_argument(
        "--suites",
        nargs="+",
        default=["vis_check", "vis_probe", "vis_shift", "vis_sibling", "hwdb_check", "hwdb_repeat"],
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cached", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())

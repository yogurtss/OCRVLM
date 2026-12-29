#!/usr/bin/env python3
"""Five integer offsets as a veto on accepted, unmodified character proposals."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from PIL import Image

from run_hncd_config import load_config
from score_dataset_metrics import matrix_data
from score_evidence import DEFAULT_MODELS, SETS, load_lines

from ocr_mech.adapters import ctc
from ocr_mech.config import digest, read, save
from ocr_mech.interventions import ctc_stability as check
from ocr_mech.metrics.dataset_scores import matrix_pair
from ocr_mech.metrics.evidence import measure


def observation(args, reader, row, texts, inputs):
    with Image.open(args.bench / row["image"]) as f:
        image = f.convert("RGB")
    pixels = sha256(image.tobytes()).hexdigest()
    if pixels != row.get("pixel_sha256", pixels):
        raise ValueError("Unexpected line pixels")
    identity = dict(
        image=pixels,
        size=list(image.size),
        texts=texts,
        revision=ctc.REVISION,
        device=args.device,
        code=[digest(mod.__file__) for mod in (check, ctc)],
    )
    key = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    path = args.cache / (key + ".json")
    if not path.exists():
        if args.cached:
            raise FileNotFoundError(path)
        save(path, dict(inputs=identity, scores=check.observe(reader, image, texts)))
    data = read(path)
    if data["inputs"] != identity:
        raise ValueError("Mismatched CTC observations")
    inputs[str(path)] = digest(path)
    return data["scores"]


def proposals(args, reader, rows, methods, margin, inputs):
    """This pass never uses the references or labels to generate alternatives."""
    active = {}
    effects = {}
    for item in rows:
        key = item["sample_id"]
        original = methods["baseline"][key]
        if original["at_limit"] or methods["center_isolated"][key]["pred"] != original["pred"]:
            continue
        primary = methods["evidence_lines"][key]
        texts = check.candidates(original["pred"], primary, methods["center_both"][key]["pred"])
        if not texts:
            continue
        values = observation(args, reader, item, texts, inputs)
        active[key] = texts
        effects[key] = check.evidence(primary, values, margin)
    return active, effects


def vetoes(effects, margin):
    """Match the edit budget within a cohort without using transcriptions."""
    decisions = {name: defaultdict(list) for name in check.RULES}
    pool = []
    for key, bits in effects.items():
        for bit, gains in bits.items():
            pool.append((gains["original"], key, bit))
            for name in check.RULES:
                if gains[name] <= margin:
                    decisions[name][key].append(bit)
    n = sum(map(len, decisions["shift_mean"].values()))
    matched = defaultdict(list)
    for _, key, bit in sorted(pool)[:n]:
        matched[key].append(bit)
    decisions["matched_margin"] = matched
    return decisions


def score(args, reader, model, cohort, inputs):
    suites = SETS[cohort]
    rows, raw = matrix_data(args.matrix, model, suites, args.bench, inputs)
    params = read(args.matrix / suites[0] / model / "run.json")["methods"]
    margin = params["evidence_lines"]["spans"]["margin"]
    methods = load_lines(args.matrix, suites, model, raw, inputs, require_ctc=True)
    parts = defaultdict(list)
    for row in rows:
        if row["source"] not in ("viscgec", "casia_hwdb2") or row["task"] != "text":
            raise ValueError("Expected handwriting line suites")
        parts[row["source"]].append(row)
    for batch in parts.values():
        active, effects = proposals(args, reader, batch, methods, margin, inputs)
        decisions = vetoes(effects, margin)
        blocked = Counter()
        systems = {k: methods[k] for k in ("baseline", "center_isolated", "center_both")}
        for name, rejected in decisions.items():
            system = systems["center_both"].copy()
            for key, bits in rejected.items():
                y = check.revert(active[key], methods["evidence_lines"][key], bits)
                blocked[name] += len(bits)
                system[key] = {"pred": y}
            systems[name] = system
        comparisons = [
            (ref, method, ref != method)
            for ref in ("baseline", "center_both")
            for method in systems
        ] + [(ref, "shift_mean", True) for ref in decisions if ref != "shift_mean"]
        for r in measure(batch, systems, matrix_pair, comparisons):
            yield dict(
                cohort=cohort,
                model=model,
                attempted=len(active),
                unavailable=sum(not e for e in effects.values()),
                edits_checked=sum(len(e) for e in effects.values()),
                vetoed=blocked[r["method"]],
                **r,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--cohorts", nargs="+", choices=list(SETS), required=True)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--cache", type=Path, default=Path("runs/evidence/ctc-shifts"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cached", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    args.bench = Path(cfg["bench_root"])
    reader = None
    if not args.cached:
        reader = ctc.LineCTC(cfg["optional_methods"]["evidence_lines"]["root"], args.device)
    records = []
    inputs = {}
    for model in args.models:
        for cohort in args.cohorts:
            records.extend(score(args, reader, model, cohort, inputs))
            print(model, cohort, len(records), flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(
            out,
            fieldnames=list(dict.fromkeys(k for row in records for k in row)),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(records)
    save(
        args.output.with_suffix(".inputs.json"),
        dict(
            inputs=inputs,
            revision=ctc.REVISION,
            device=args.device,
            bootstrap=dict(seed=20261226, draws=10000, unit="group_id"),
            output_sha256=digest(args.output),
        ),
    )


if __name__ == "__main__":
    main()

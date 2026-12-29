#!/usr/bin/env python3
"""Keep a disputed glyph fixed and reorder context before accepting a PP6 correction."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from PIL import Image

from evidence_ctc import load_control
from run_hncd_config import load_config
from score_dataset_metrics import matrix_data
from score_evidence import DEFAULT_MODELS
from score_line_risk import BATCHES, ROOT

from ocr_mech.adapters import ctc
from ocr_mech.config import digest, read, save
from ocr_mech.interventions import ctc_context as check
from ocr_mech.interventions import ctc_stability, line_evidence, line_scope, word_views
from ocr_mech.metrics.dataset_scores import matrix_pair
from ocr_mech.metrics.evidence import measure
from ocr_mech.report.evidence_tables import write_table


def observation(args, reader, row, parent, record, edits, inputs):
    with Image.open(args.bench / row["image"]) as f:
        image = f.convert("RGB")
    pixels = sha256(image.tobytes()).hexdigest()
    if pixels != row.get("pixel_sha256", pixels):
        raise ValueError("Mismatched pixels")
    if parent["masked_input"] != record["masked_input"]:
        raise ValueError("Mismatched input bands")
    if parent["masked_input"]:
        image = line_scope.Band(**parent["band"]).isolate(image)
    identity = dict(
        pixels=sha256(image.tobytes()).hexdigest(), size=list(image.size),
        text=record["line_read"], edits={str(k): list(v) for k, v in edits.items()},
        device=args.device, revision=ctc.REVISION, code=args.code,
    )
    key = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    path = args.cache / f"{key}.json"
    if not path.exists():
        if args.cached:
            raise FileNotFoundError(path)
        data = check.observe(reader, image, record["line_read"], edits)
        save(path, dict(inputs=identity, observation=data))
    stored = read(path)
    if stored["inputs"] != identity:
        raise ValueError("Stale CTC observation")
    inputs[str(path)] = digest(path)
    return stored["observation"]


def proposals(args, reader, rows, parents, records, margin, inputs):
    active, scores = {}, {}
    counts = Counter()
    for row in rows:
        key = row["sample_id"]
        parent, record = parents[key], records[key]
        paths, edits = check.changes(parent, record)
        if not edits:
            continue
        counts["attempted"] += len(edits)
        active[key] = paths
        obs = observation(args, reader, row, parent, record, edits, inputs)
        if "reason" in obs:
            counts[obs["reason"]] += len(edits)
            continue
        if set(obs["scores"]) != {str(k) for k in edits}:
            raise ValueError("Mismatched proposals")
        for k, values in obs["scores"].items():
            if "reason" in values:
                counts[values["reason"]] += 1
            else:
                bit = int(k)
                scores[key, bit] = check.thresholds(record, bit, values, margin)
                counts["checked"] += 1
    columns = "attempted checked drift alignment cuts path".split()
    if counts["attempted"] != sum(counts[k] for k in columns[1:]):
        raise ValueError("Inconsistent coverage")
    return active, scores, {k: counts[k] for k in columns}


def systems(parent, active, scores):
    blocked = {
        name: [pair for pair, s in scores.items() if s[name] <= 0] for name in check.RULES
    }
    ranked = sorted(scores, key=lambda k: (scores[k]["original"], k))
    blocked["matched_margin"] = ranked[:len(blocked["near"])]
    for name, bits in blocked.items():
        result = parent.copy()
        locations = defaultdict(list)
        for key, bit in bits:
            locations[key].append(bit)
        for key, group in locations.items():
            result[key] = dict(pred=ctc_stability.revert(active[key], parent[key], group))
        yield name, result, len(bits)


def process(args, reader, batch, inputs):
    name, suites = BATCHES[batch]
    matrix = args.root / batch
    lock = ROOT / f"configs/datasets/{name}.lock.json"
    inputs[str(lock)] = digest(lock)
    manifests = read(lock)["manifests"]
    line, joint = ("spanning_line", "spanning_fields") if batch == "grid" else (
        "line_prefilter", "filtered_fields"
    )
    for suite in suites:
        if digest(matrix / suite / "manifest.jsonl") != manifests[suite]:
            raise ValueError("Unregistered inputs")
        pp6 = load_control(matrix / suite, inputs)
        for model in args.models:
            rows, raw = matrix_data(matrix, model, [suite], args.bench, inputs)
            params = read(matrix / suite / model / "run.json")["methods"][joint]
            if params.get("parent_method", "line_prefilter") != line:
                raise ValueError("Different source view for the field review")
            margin = params["primary"]["spans"]["margin"]
            if not pp6 or set(pp6) != set(raw[line]):
                raise ValueError("Missing control")
            active, scores, counts = proposals(
                args, reader, rows, raw[line], raw[joint], margin, inputs
            )
            table = {k: raw[k] for k in ("baseline", line, joint)}
            table["ctc_only"] = pp6
            vetoed = {}
            for rule, result, blocked in systems(raw[joint], active, scores):
                table[rule] = result
                vetoed[rule] = blocked
            contrasts = [
                (joint, method, method != joint) for method in table
            ] + [(method, "near", True) for method in table if method not in (joint, "near")]
            for row in measure(rows, table, matrix_pair, contrasts):
                yield dict(
                    batch=batch, suite=suite, model=model, **counts,
                    vetoed=vetoed.get(row["method"], 0), **row,
                )
            print(suite, model, counts, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument("--root", type=Path, default=Path("runs/evidence"))
    parser.add_argument("--batch", choices=BATCHES, nargs="+", required=True)
    parser.add_argument("--models", nargs="+", choices=DEFAULT_MODELS, default=DEFAULT_MODELS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cached", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.batch)) != len(args.batch) or len(set(args.models)) != len(args.models):
        parser.error("Duplicate matrix or model")
    cfg = load_config(args.config)
    args.bench = Path(cfg["bench_root"])
    args.cache = args.root / "ctc-context"
    modules = (ctc, ctc_stability, check, line_scope, line_evidence, word_views)
    args.code = [digest(m.__file__) for m in modules]
    inputs = {str(p): digest(p) for p in (__file__, args.config)}
    reader = None
    if not args.cached:
        reader = ctc.LineCTC(cfg["optional_methods"]["evidence_lines"]["root"], args.device)
    results = (r for key in args.batch for r in process(args, reader, key, inputs))
    print(write_table(results, args.output), "paired comparisons")
    save(args.output.with_suffix(".inputs.json"), dict(
        inputs=inputs, revision=ctc.REVISION, device=args.device, code=args.code,
        bootstrap=dict(seed=20261226, draws=10000, unit="group_id"), output=digest(args.output),
    ))

#!/usr/bin/env python3
"""Retry a dense line only when the first, unmasked read suggests neighboring text."""

from argparse import ArgumentParser
from collections import defaultdict
from copy import deepcopy
import gc
import json
from pathlib import Path

from PIL import Image
import torch

from benchmark_frozen_mini import fingerprint, protocol
from run_hncd_config import load_config
from score_dataset_metrics import matrix_data
from score_evidence import load_lines
from score_line_risk import BATCHES
from ocr_mech.config import digest, read, save
from ocr_mech.data.single_reader import pixel_hash
from ocr_mech.experiments.frozen_inference import FrozenReader
from ocr_mech.interventions import grid_retry
from ocr_mech.metrics import grid_lines
from ocr_mech.metrics.border_ink import compare_lines
from ocr_mech.metrics.dataset_scores import matrix_pair
from ocr_mech.metrics.evidence import measure
from ocr_mech.report.evidence_tables import MODELS, write_table

ORDINARY = dict(BATCHES, cells=("cell_retest", ("hwdb_cells", "vis_cells")))
DOUBLE = {"double": ("double_rows", ("double_synthetic", "double_merged"))}


def originals(args, cfg, model, batch, suite, lock, inputs):
    root = args.root / batch
    key = root / suite
    info = read(key / model / "run.json")
    expected = read(lock)
    sha = expected[suite]["sha256"] if batch == "double" else expected["manifests"][suite]
    if (info["model"], info["runtime"], info["seed"], info["manifest_sha256"]) != (
        cfg["models"][model], cfg["runtime"], cfg["seed"], sha
    ):
        raise ValueError("Wrong line source or configuration")
    bench = Path(cfg["bench_root"])
    rows, data = matrix_data(root, model, [suite], bench, inputs)
    direct = batch in ("grid", "cells", "double")
    fields = "grid_fields" if direct else "filtered_fields"
    first = "grid_line" if direct else "line_prefilter"
    for method in [first, *([] if batch == "double" else [fields])]:
        if info["methods"][method] != cfg["optional_methods"][method]:
            raise ValueError("Grid options changed")
    if direct:
        chosen = data
    else:
        systems = load_lines(root, [suite], model, data, inputs, require_ctc=True)
        controls = {m: systems[m] for m in ("baseline", "checked_fields")}
        controls.update({m: data[m] for m in ("line_prefilter", "filtered_fields")})
        chosen, _ = grid_lines.replay(bench, rows, controls)
    return rows, data["baseline"], chosen["grid_line"], chosen.get("grid_fields")


def evaluate(args, cfg, model, inputs):
    reader = None
    bench = Path(cfg["bench_root"])
    signature = protocol(cfg, model, args.device)
    settings = dict(protocol=signature, driver=digest(__file__))
    folder = args.root / "line-retry" / model
    attempted = 0
    for batch, (lockname, names) in (DOUBLE if args.double else ORDINARY).items():
        for suite in names:
            lock = Path("configs/datasets") / (lockname + ".lock.json")
            inputs[str(lock)] = digest(lock)
            run = read(args.root / batch / suite / model / "run.json")
            if run["local_weights"] != signature["weights"]:
                raise ValueError("Different local model")
            rows, raw, parent, fields = originals(args, cfg, model, batch, suite, lock, inputs)
            out = defaultdict(dict)
            fired, used, newline = set(), set(), set()
            for r in rows:
                key = r["sample_id"]
                path = bench / r["image"]
                with Image.open(path) as f:
                    image = f.convert("RGB")
                pixels = pixel_hash(image)
                if pixels != r["pixel_sha256"]:
                    raise ValueError("Image changed after selection")
                initial = dict(parent[key], masked_input=parent[key].get("masked_input", False))
                reference = initial if args.double else fields[key]
                band = grid_retry.candidate(image, initial)
                alternate = None
                if band is not None:
                    fired.add(key)
                    if "\n" in initial["pred"]:
                        newline.add(key)
                    request = "grid_line" if args.double else "grid_fields"
                    identity = dict(sample=key, request=request, settings=fingerprint(settings),
                                    pixels=pixels, first=initial["pred"], band=vars(band))
                    file = folder / suite / (key + ".json")
                    if not args.cached and not file.exists():
                        if reader is None:
                            reader = FrozenReader(deepcopy(cfg), model, "line", request, args.device)
                        item = grid_retry.transcribe(reader, path)
                        save(file, dict(identity=identity, result=item, digest=fingerprint(item)))
                    record = read(file)
                    item = record["result"]
                    if (record["identity"] != identity or record["digest"] != fingerprint(item)
                            or item["initial"] != initial["pred"] or not item["retried"]):
                        raise ValueError("Reread differs from the original inputs")
                    inputs[str(file)] = digest(file)
                    if item["accepted"]:
                        used.add(key)
                        alternate = dict(pred=item["pred"], truncated=False)
                    elif item["pred"] != reference["pred"]:
                        raise ValueError("Rejected reread did not retain the original output")
                choices = grid_retry.choose(initial, reference, alternate)
                if alternate and choices["retry_line"] != alternate["pred"]:
                    raise ValueError("Reread violates the acceptance rule")
                for m, text in choices.items():
                    out[m][key] = dict(pred=text)
            out["baseline"] = raw
            attempted += len(fired)
            print(model, suite, len(rows), "inputs", len(fired), "extra", len(used), "accepted",
                  flush=True)
            for level in sorted({r["tier"] for r in rows}) if args.double else ["all"]:
                subset = [r for r in rows if level == "all" or r["tier"] == level]
                ids = {r["sample_id"] for r in subset}
                counts = dict(
                    model=model, batch=batch, suite=suite, level=level,
                    retried=len(fired & ids), accepted=len(used & ids),
                    newline_tries=len(newline & ids), newline_accepted=len(newline & used & ids),
                )
                if args.double:
                    single = {k: out[k] for k in ("baseline", "grid_line", "newline_line", "retry_line")}
                    for row in compare_lines(subset, single):
                        yield dict(**counts, reference="baseline", **row)
                else:
                    pairs = [("baseline", k, True) for k in out]
                    for suffix in ("line", "fields"):
                        for ref in ("grid_", "newline_"):
                            pairs.append((ref + suffix, "retry_" + suffix, True))
                    for row in measure(subset, out, matrix_pair, pairs):
                        yield dict(**counts, **row)
    print(model, attempted, "total additional reads", flush=True)
    del reader
    gc.collect()
    if args.device.startswith("cuda") and not args.cached:
        torch.cuda.empty_cache()


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--root", type=Path, default=Path("runs/evidence"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--double", action="store_true", help="Test both-line controls separately")
    p.add_argument("--cached", action="store_true")
    p.add_argument("--models", choices=MODELS, nargs="+", default=MODELS)
    p.add_argument("--output", type=Path)
    p.add_argument("--image", type=Path)
    p.add_argument("--single", action="store_true", help="Use only the VLM on a supplied image")
    args = p.parse_args()
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    if args.image:
        if args.cached or args.double or args.output or len(args.models) != 1:
            p.error("Supply one model for image-only inference")
        reader = FrozenReader(cfg, args.models[0], "line",
                              "grid_line" if args.single else "grid_fields", args.device)
        print(json.dumps(grid_retry.transcribe(reader, args.image), ensure_ascii=False))
    elif (not args.output or args.single or len(set(args.models)) != len(args.models)):
        p.error("Supply --output and distinct models for scoring")
    else:
        files = [args.config, __file__, grid_retry.__file__, grid_lines.__file__]
        inputs = {str(f): digest(f) for f in files}
        results = [row for m in args.models for row in evaluate(args, cfg, m, inputs)]
        print(write_table(results, args.output), "retry scores")
        save(args.output.with_suffix(".inputs.json"), dict(inputs=inputs, output=digest(args.output)))

#!/usr/bin/env python3
"""Compare standalone, visual and joint reading with a matched line-selection decision."""

from argparse import ArgumentParser, Namespace
from pathlib import Path

from PIL import Image

from evidence_ctc import load_control
import probe_grid_auxiliary as auxiliary
from review_line_fields import load_review
from run_hncd_config import load_config
from score_dataset_metrics import matrix_data
from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.data.single_reader import pixel_hash
from ocr_mech.interventions import local_line
from ocr_mech.interventions.line_scope import Band
from ocr_mech.metrics import reader_contrast
from ocr_mech.report.evidence_tables import MODELS, write_table


def setup(args, inputs):
    runs = {}
    for directory in args.reads:
        meta = directory / "inputs.json"
        inputs[str(meta)] = digest(meta)
        info = read(meta)
        device = info["settings"]["device"]
        expected = auxiliary.protocol(Namespace(device=device, config=args.config))
        if device in runs or device not in ("cuda:0", "cpu") or info["settings"] != expected:
            raise ValueError("Repeated device or inconsistent PP6 setup")
        runs[device] = (directory, info)
    return runs


def predictions(row, systems, field_reviews, fallback):
    """Replay only a vetoed prefilter. Preserve direct grid outputs where present."""
    k = row["sample_id"]
    raw = systems["baseline"][k]
    if field_reviews is None:
        return raw, systems["grid_line"][k], systems["grid_fields"][k]
    line, joint = systems["line_prefilter"][k], systems["filtered_fields"][k]
    if line["masked_input"] != joint["masked_input"]:
        raise ValueError("Different masked inputs recorded by VLM and field check")
    if fallback:
        if not line["masked_input"]:
            raise ValueError("Veto without an initial mask")
        f = dict(field_reviews[k], masked_input=False,
                 line_read=systems["evidence_lines"][k].get("line_read"))
        return raw, dict(raw, masked_input=False), f
    return raw, line, joint


def verify_image(image, selected, entry):
    """Reconstruct the actual VLM input from the logged band, including sloped borders."""
    masked = selected["masked_input"]
    if masked != entry["masked"]:
        raise ValueError("Different grid selection")
    changed = Band(**selected["band"]).isolate(image) if masked else image
    if pixel_hash(image) != entry["pixels"] or pixel_hash(changed) != entry["result"]:
        raise ValueError("The two readers received different RGB inputs")


def read_group(args, cfg, name, runs, inputs):
    folder, suites, n = auxiliary.GROUPS[name]
    target = args.root / ("transfer-fresh" if folder == "transfer" else folder)
    bench = Path(cfg["bench_root"])
    observations, controls, cases = {d: {} for d in runs}, {}, []
    for suite in suites:
        batch = args.root / folder / suite
        manifest = batch / "manifest.jsonl"
        batch_rows = read_rows(manifest)
        inputs[str(manifest)] = digest(manifest)
        earlier = load_control(batch, inputs)
        if (not earlier or controls.keys() & earlier.keys()
                or earlier.keys() != {r["sample_id"] for r in batch_rows}):
            raise ValueError("Missing or repeated independent controls")
        cases.extend(batch_rows)
        controls.update(earlier)
        for device, (directory, info) in runs.items():
            path = directory / (suite + ".json")
            settings = dict(info["settings"], suite=suite, manifest=inputs[str(manifest)])
            obs = auxiliary.cached(path, settings, batch_rows, inputs)
            if info["inputs"][str(path)] != inputs[str(path)]:
                raise ValueError("Independent PP6 output changed")
            observations[device].update(obs)
    if len(cases) != n:
        raise ValueError(f"Unexpected size of {name}")
    vetoed = {}
    for row in cases:
        k = row["sample_id"]
        with Image.open(bench / row["image"]) as im:
            image = im.convert("RGB")
            changed, note = local_line.views(image)
            reason = note["reason"]
            meta = dict(pixels=pixel_hash(image), result=pixel_hash(changed), masked=note["masked_input"])
        if any(v[k][key] != value for v in observations.values() for key, value in meta.items()):
            raise ValueError("Different independent image selection")
        vetoed[k] = reason == "grid"
    tables, direct = {}, set()
    for model in MODELS:
        rows, systems = matrix_data(target, model, suites, bench, inputs)
        if cases != rows:
            raise ValueError("Different cases between the two readers")
        available = set(reader_contrast.DIRECT) <= systems.keys()
        direct.add(available)
        reviews = None if available else {}
        required = ("grid_line", "grid_fields") if available else (
            "evidence_lines", "line_prefilter", "filtered_fields",
        )
        for suite in suites:
            path = target / suite / model
            run = read(path / "run.json")
            if ((run["model"], run["seed"], run["runtime"]) !=
                    (cfg["models"][model], cfg["seed"], cfg["runtime"])):
                raise ValueError("Different VLM config")
            if any(run["methods"][k] != cfg["optional_methods"][k] for k in required):
                raise ValueError("Unexpected line intervention")
            if reviews is not None:
                fields = load_review(path, "evidence_lines", inputs, "cuda")
                if not fields:
                    raise ValueError(f"Run the CUDA field review for {suite} and {model}")
                reviews.update(fields)
        table = {t: {} for t in reader_contrast.DIRECT}
        for row in rows:
            key = row["sample_id"]
            veto = reviews is not None and vetoed[key]
            raw, line, joint = predictions(row, systems, reviews, veto)
            with Image.open(bench / row["image"]) as im:
                verify_image(im.convert("RGB"), line, next(iter(observations.values()))[key])
            table["baseline"][key] = raw
            table["grid_line"][key] = line
            table["grid_fields"][key] = joint
        tables[model] = table
    if len(direct) != 1:
        raise ValueError("Mixed direct and replayed cohorts")
    execution = "direct" if direct.pop() else "replay"
    for source in sorted({r["source"] for r in cases}):
        rows = [r for r in cases if r["source"] == source]
        ids = [r["sample_id"] for r in rows]
        pool = {m: {t: {k: data[k] for k in ids} for t, data in table.items()}
                for m, table in tables.items()}
        for device, data in observations.items():
            subset = {k: data[k] for k in ids}
            for row in reader_contrast.compare(rows, subset, pool):
                kept = [k for k in ids if row["subset"] == "all" or
                        not any(s["baseline"][k]["at_limit"] for s in pool.values())]
                details = {}
                if row["model"] == "pp6":
                    details["prior_drift"] = sum(controls[k]["pred"] != data[k]["raw"] for k in kept)
                    if "cpu" in observations:
                        details["cpu_grid_drift"] = sum(
                            observations["cpu"][k]["pred"] != data[k]["pred"] for k in kept
                        )
                yield dict(cohort=name, device=device, vlm=execution, **details, **row)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/evidence"))
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--reads", nargs="+", required=True, type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    cfg = load_config(args.config)
    files = [args.config, __file__, auxiliary.__file__, reader_contrast.__file__]
    inputs = {str(f): digest(f) for f in files}
    sources = setup(args, inputs)
    records = []
    for group in auxiliary.GROUPS:
        records.extend(read_group(args, cfg, group, sources, inputs))
        print(group, "paired", flush=True)
    reader_contrast.adjust(records, MODELS)
    print(write_table(records, args.output), "paired contrasts")
    save(args.output.with_suffix(".inputs.json"), dict(inputs=inputs, output=digest(args.output)))

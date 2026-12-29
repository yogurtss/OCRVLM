#!/usr/bin/env python3
"""Swap two candidates in a fixed block reader on existing and newly expanded word crops."""

from argparse import ArgumentParser, Namespace
from collections import defaultdict
from copy import deepcopy
import gc
from hashlib import sha256
from pathlib import Path

from PIL import Image
import torch

from benchmark_frozen_mini import fingerprint, protocol
from build_sibling_blocks import LOCK, PARENT
from probe_block_check import BlockProbe
from run_hncd_config import load_config
from score_dataset_metrics import matrix_data
from score_evidence import SETS
from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.experiments.frozen_inference import FrozenReader
from ocr_mech.interventions import spelling_priority as priority
from ocr_mech.metrics.dataset_scores import DATASETS, OMNI, REAL, matrix_pair
from ocr_mech.metrics.evidence import measure
from ocr_mech.metrics.mini_cases import LOCAL, archive_groups
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs
from ocr_mech.report.evidence_tables import MODELS, write_table


FOLDERS = {
    "mini": "legacy", "archive": "legacy", "paired_text": "paired", "natural_text": "stress",
    "small_text": "stress", "public_dev": "docs", "public_test": "docs",
    "screen_check": "docs", "screen_repeat": "docs",
}
EXTRA = "sibling_blocks"


def old(cfg, args, model, cohort, inputs):
    params = Namespace(matrix=args.root / FOLDERS[cohort], cache=args.root / "paragraph-rows",
                       words=args.root / "block-words", device=args.device, cached=True)
    probe = BlockProbe(params, cfg, model, inputs)
    probe.check(SETS[cohort])
    rows, systems = matrix_data(params.matrix, model, SETS[cohort], probe.root, inputs)
    if cohort == "archive":
        rows = archive_groups(rows)
    rows = [r for r in rows if r["task"] == "text" and r["granularity"] == "block"]
    data = {}
    for row in rows:
        key = row["sample_id"]
        choices, route, _, _ = probe.process(row, systems)
        data[key] = priority.decide(choices, route, systems["document_extent"][key]["reason"])
    return rows, data


def extra(cfg, args, model, inputs):
    spec = read(LOCK)
    root = Path(cfg["bench_root"])
    path = root / "sibling_blocks/manifest.jsonl"
    inputs[str(path)] = digest(path)
    if inputs[str(path)] != spec["file"] or spec["parent"] != digest(PARENT):
        raise ValueError("Changed paragraph selection")
    rows = read_rows(path)
    if (len(rows), sum(len(r["spans"]) for r in rows)) != (103, 108):
        raise ValueError("Unexpected strip count")
    reader = None
    data = {}
    identity = dict(protocol=protocol(cfg, model, args.device), script=digest(__file__),
                    blocks=digest(LOCK))
    scope = args.root / "sibling-blocks" / model
    settings = scope / "settings.json"
    if not settings.exists() and not args.cached:
        save(settings, identity)
    if read(settings) != identity:
        raise ValueError("Changed paragraph inputs")
    inputs[str(settings)] = digest(settings)
    for i, row in enumerate(rows, 1):
        key = row["sample_id"]
        image = root / row["image"]
        with Image.open(image) as f:
            pixels = sha256(f.convert("RGB").tobytes()).hexdigest()
        if pixels != row["pixel_sha256"]:
            raise ValueError("Changed paragraph pixels")
        path = scope / (key + ".json")
        header = dict(settings=inputs[str(settings)], pixels=pixels, sample=key)
        if not args.cached and not path.exists():
            if reader is None:
                reader = FrozenReader(deepcopy(cfg), model, "paragraph", "revised", args.device)
            record = priority.read_block(reader, image)
            save(path, dict(header=header, item=record, digest=fingerprint(record)))
        entry = read(path)
        if entry["header"] != header or entry["digest"] != fingerprint(entry["item"]):
            raise ValueError("Different sibling-block observation")
        inputs[str(path)] = digest(path)
        data[key] = entry["item"]
        if i % 10 == 0 or i == len(rows):
            print(model, EXTRA, i, "of", len(rows), flush=True)
    if reader is not None:
        del reader
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    return rows, data


def summarize(rows, items, upstream):
    keys = {r["sample_id"] for r in rows}
    if not keys or len(keys) != len(rows) or keys != items.keys():
        raise ValueError("Expected exactly one decision per paragraph")
    groups = defaultdict(list)
    for r in rows:
        groups[(DATASETS | LOCAL)[r["source"]]].append(r)
    for dataset, subset in groups.items():
        pool = defaultdict(dict)
        overlap = dict(gap_overlap=0, printed_overlap=0, movable=0, grid=0)
        for row in subset:
            key = row["sample_id"]
            record = items[key]
            choices = record["choices"]
            overlap["grid"] += record["route"] == "grid"
            if record["movable"]:
                overlap["movable"] += 1
                overlap["gap_overlap"] += choices["spelling_gap"] != choices["baseline"]
                overlap["printed_overlap"] += choices["printed_agreement"] != choices["baseline"]
            for method, text in choices.items():
                pool[method][key] = dict(pred=text)
        pairs = [("baseline", k, True) for k in pool]
        pairs += [(k, priority.LOCAL, True) for k in (
            "review", "block_check", "block_major", priority.PRINTED, "spelling_gap"
        )]
        pairs.append(("block_no_gap", priority.PRINTED, True))
        scorer = upstream if dataset in (OMNI, REAL) else matrix_pair
        tag = {OMNI: "v16", REAL: "v15"}.get(dataset, "local_crop")
        for r in measure(subset, pool, scorer, pairs):
            yield dict(protocol=tag, **overlap, **r)


def evaluate(cfg, args):
    upstream = upstream_pairs(args.upstream_root) if any(c != EXTRA for c in args.cohorts) else None
    paths = [args.config, __file__, priority.__file__, LOCK]
    inputs = {str(f): digest(f) for f in paths}
    results = []
    for model in args.models:
        for cohort in args.cohorts:
            rows, data = (extra(cfg, args, model, inputs) if cohort == EXTRA
                          else old(cfg, args, model, cohort, inputs))
            for r in summarize(rows, data, upstream):
                results.append(dict(cohort=cohort, model=model, **r))
            print(model, cohort, len(rows), "paragraphs", flush=True)
    print(write_table(results, args.output), "priority comparisons")
    save(args.output.with_suffix(".inputs.json"), dict(
        inputs=inputs, revisions=REVISIONS, output=digest(args.output),
    ))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--root", type=Path, default=Path("runs/evidence"))
    p.add_argument("--upstream-root", type=Path, default=Path("runs/tri_audit/dataset_scores"))
    p.add_argument("--models", choices=MODELS, nargs="+", default=MODELS)
    p.add_argument("--cohorts", choices=[*FOLDERS, EXTRA], nargs="+", default=[EXTRA])
    p.add_argument("--output", type=Path)
    p.add_argument("--image", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--cached", action="store_true")
    args = p.parse_args()
    if any(len(v) != len(set(v)) for v in (args.models, args.cohorts)):
        p.error("Repeated cohort or model")
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    if args.image:
        if args.cached or len(args.models) != 1 or args.output:
            p.error("Single image inference needs one model and no output table")
        reader = FrozenReader(cfg, args.models[0], "paragraph", "revised", args.device)
        print(priority.read_block(reader, args.image)["choices"][priority.LOCAL])
    elif not args.output:
        p.error("Provide --output or --image")
    else:
        evaluate(cfg, args)

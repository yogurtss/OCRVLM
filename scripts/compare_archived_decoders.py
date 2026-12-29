#!/usr/bin/env python3
"""Compare both Paddle readers with all six earlier decoders on the same original 375 crops."""

from argparse import ArgumentParser, Namespace
from pathlib import Path

from audit_checked_mini import adjusted, batches
import benchmark_checked_mini as bench
from run_hncd_config import load_config
from ocr_mech.config import digest, read, save
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs
from ocr_mech.report.evidence_tables import write_table


INDEX = Path("configs/datasets/archived_decoders.lock.json")
PIN = "2ca2642399b6d3412c7973871cfeee5f6b1c6644f5cccc527c9c7cee0841f388"
MODELS = {"paddle18": "paddleocr_vl18", "paddle16": "paddleocr_vl16"}
DECODERS = ("oacd_mean", "hncd_v2_lex", "ds_dcd", "ds_dcd_plus", "bvce", "bvce_c3e")


def validated(rows, records, raw=None):
    """Require one complete ordered archive. No partial comparisons or filtering."""
    if not rows or len(records) != len(rows):
        raise ValueError("Incorrect number of transcriptions")
    result = {}
    for r, v in zip(rows, records, strict=True):
        key = r["sample_id"]
        fields = ("source", "task", "quadrant", "sample_id")
        if key in result or any(v[k] != r[k] for k in fields):
            raise ValueError("Unexpected identity or order")
        limit = dict(formula=1024, table=4096, text=512)[r["task"]]
        if (type(v["n_tokens"]) is not int or not 0 <= v["n_tokens"] <= limit
                or not isinstance(v["pred"], str)):
            raise ValueError("Invalid prediction or output size")
        if raw is not None and any(raw[key][k] != v[k] for k in ("pred", "n_tokens")):
            raise ValueError("Unmatched historical baseline")
        result[key] = v
    return result


def baselines(args, rows, model, files, index):
    native = args.root / "legacy" / "mini" / model / "baseline.jsonl"
    files[str(native)] = digest(native)
    compare = validated(rows, bench.direct.read_rows(native))
    out = {}
    for method in ("baseline", *DECODERS):
        suffix = f"{MODELS[model]}/{method}.jsonl"
        path = args.archive / suffix
        files[str(path)] = digest(path)
        if index[suffix] != files[str(path)]:
            raise ValueError(f"Changed original archive at {path}")
        ref = compare if method == "baseline" else None
        out[method] = validated(rows, bench.direct.read_rows(path), ref)
    return out


def combined(args, cfg, model, cases, files, raw):
    folder = args.root / "checked-direct"
    notes = folder / "scores.inputs.json"
    files[str(notes)] = digest(notes)
    receipt = read(notes)
    if (receipt["split"] != "lock" or receipt["revisions"] != REVISIONS
            or receipt["output"] != digest(folder / "scores.csv")):
        raise ValueError("Primary score receipt mismatch")
    opts = Namespace(output=folder, device=args.device, cached=True, split="lock")
    extra = {}
    records = bench.inference(opts, cfg, model, cases, extra)
    if any(receipt["inputs"][key] != sha for key, sha in extra.items()):
        raise ValueError("Changed image, method or output")
    files.update(extra)
    if records.keys() != raw.keys() or any(records[k]["original"] != r["pred"] for k, r in raw.items()):
        raise ValueError("Recomputed baseline differs from the archive")
    return {k: r["pred"] for k, r in records.items()}


def run(args):
    if digest(INDEX) != PIN:
        raise ValueError("Changed archive index")
    index = read(INDEX)
    if {f"{d}/{m}.jsonl" for d in MODELS.values() for m in ("baseline", *DECODERS)} != index.keys():
        raise ValueError("Incomplete set of historical predictions")
    cfg = load_config(args.config)
    files = {str(k): digest(k) for k in (args.config, INDEX, __file__, bench.__file__)}
    manifest = Path(cfg["bench_root"])
    rows, cases = bench.roster(manifest, files, "lock")
    groups = batches(rows, cases, set())
    pairs = upstream_pairs(args.upstream_root)
    comparisons = []
    for model in MODELS:
        archive = baselines(args, rows, model, files, index)
        raw = archive["baseline"]
        result = {k: r["pred"] for k, r in raw.items()}
        if not args.native:
            result = combined(args, cfg, model, cases, files, raw)
        for label in DECODERS:
            systems = {k: dict(original=r["pred"], spaced=raw[k]["pred"], pred=result[k], pp6=0)
                       for k, r in archive[label].items()}
            for record in bench.summarize(groups, systems, model, pairs):
                clean = {k: v for k, v in record.items() if k not in ("pp6_forwards", "method")
                         and not k.startswith("vs_spaced_")}
                clean["reference_score"] = clean.pop("baseline")
                clean["baseline"] = clean.pop("spaced")
                comparisons.append(dict(reference=label, method="baseline" if args.native else record["method"],
                                        **clean))
        print(model, len(rows), "matched greedy outputs and lengths", len(DECODERS), "decoders", flush=True)
    path = args.output or args.root / ("archive-native.csv" if args.native else "archive-checked.csv")
    print(write_table(adjusted(comparisons, 120), path), path)
    save(path.with_suffix(".inputs.json"), dict(inputs=files, revisions=REVISIONS, output=digest(path)))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--archive", type=Path, default=Path("runs/ds_dcd_lockbox/mini_lock"))
    cli.add_argument("--root", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--upstream-root", type=Path, default=Path("runs/tri_audit/dataset_scores"))
    cli.add_argument("--output", type=Path)
    cli.add_argument("--native", action="store_true", help="Compare archived decoders against greedy outputs")
    run(cli.parse_args())

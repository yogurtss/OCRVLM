#!/usr/bin/env python3
"""Batch frozen OCR experiments. All paths are relative to the repository root."""

import argparse
from hashlib import sha256
import shutil
from functools import lru_cache
import json
import multiprocessing
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import eval_mini_suite as scoring
from run_hncd_config import load_config
from ocr_mech.config import digest, save
from ocr_mech.data import omnidoc16
from ocr_mech.data.server import (
    check_ratio,
    composition,
    sample_groups,
    limit_per_task,
    read_rows,
    render_suite,
    validate_manifest,
    validate_rows,
    write_rows,
)
from ocr_mech.experiments.matrix import bind_run, choose, merge, plan, worker
from ocr_mech.experiments.records import provenance, record_run, snapshot_config
from ocr_mech.metrics.matrix import breakdown
from ocr_mech.report.matrix import REPORTS, write_reports

ROOT = Path(__file__).resolve().parents[1]


def configure_data(cfg, args):
    if args.dataset_config:
        data = load_config(args.dataset_config)
        unknown = data.keys() - {"bench_root", "suites", "ratio", "seed"}
        if unknown:
            raise ValueError(f"Unknown dataset options: {sorted(unknown)}")
        cfg["suites"].update(data.pop("suites", {}))
        cfg.update(data)
    if args.bench_root:
        cfg["bench_root"] = str(args.bench_root)
    cfg["seed"] = int(args.seed if args.seed is not None else cfg["seed"])
    names = choose(args.suites, cfg["suites"])
    if args.manifest or args.image_root:
        if len(names) != 1:
            raise ValueError("--manifest / --image-root require exactly one suite")
        spec = cfg["suites"][names[0]]
        if args.manifest:
            spec["manifest"] = str(args.manifest)
            spec.pop("build", None)
            spec.pop("generate", None)
        if args.image_root:
            spec["image_root"] = str(args.image_root)
    for key in names:
        spec = cfg["suites"][key]
        spec["seed"] = int(args.seed if args.seed is not None else spec.get("seed", cfg["seed"]))
        spec["ratio"] = check_ratio(
            args.ratio if args.ratio is not None else spec.get("ratio", cfg.get("ratio", 1))
        )
    return names


def prepare(cfg, args, suite, matrix, count, record):
    spec = cfg["suites"][suite]
    root = (Path(cfg["bench_root"]) / spec.get("root", ".")).resolve()
    image_root = (root / spec.get("image_root", ".")).resolve()
    manifest = (root / spec["manifest"]).resolve()
    excludes = [root / path for path in spec.get("exclude", [])]
    seed = spec["seed"]
    ratio = spec["ratio"]
    rates = spec.get("source_ratios", {})
    omni = spec.get("format") == "omnidoc16"
    download = omni and args.download_omnidoc16 and not (args.merge_only or args.dry_run)
    for name in matrix:
        if "training_manifest" in cfg["models"][name]:
            excludes.append(Path(cfg["models"][name]["training_manifest"]))
    dest = Path(args.output_root or cfg["output_root"]) / suite
    selection = dict(
        manifest=str(manifest),
        image_root=str(image_root),
        seed=seed,
        ratio=ratio,
        source_ratios=rates,
    )
    if ratio != 1 or rates or seed != 20261224:
        signature = sha256(json.dumps(selection, sort_keys=True).encode()).hexdigest()[:12]
        dest /= f"ratio_{ratio:g}_{signature}"
    if args.limit_per_task:
        dest /= f"per_task_{args.limit_per_task}"
    if not omni and not manifest.is_file() and not args.merge_only and not args.dry_run:
        if "generate" in spec:
            render_suite(manifest, root, spec["generate"])
        elif "build" in spec:
            from build_full_benchmark import build_from_config

            build = Path(spec["build"])
            build_cfg = load_config(build)
            target = root / Path(build_cfg["manifest"]).relative_to(build_cfg["bench_root"])
            if not target.exists():
                build_from_config(build, bench_root=root)
    if not manifest.is_file() and args.dry_run:
        builder = "--download-omnidoc16" if omni else spec.get("generate") or spec.get("build")
        print(f"{suite}: missing {manifest}, builder={builder}")
        return
    if omni:
        selection["revision"] = omnidoc16.REVISION
        original = omnidoc16.load_regions(manifest, spec, dest.resolve(), download)
        validate_rows(
            original,
            manifest,
            image_root,
            excludes,
            check_images=False,
            normalize_group=omnidoc16.document_id,
        )
    else:
        original = validate_manifest(
            manifest, image_root, excludes, check_images=not args.merge_only
        )
    rows = limit_per_task(sample_groups(original, seed, ratio, rates), args.limit_per_task)
    if not omni and (
        image_root != (ROOT / "data/benchmarks").resolve()
        or image_root != Path(cfg["bench_root"]).resolve()
    ):
        rows = [dict(row, image=str((image_root / row["image"]).resolve())) for row in rows]
    before, selected = composition(original), composition(rows)
    print(
        f"{suite}: {len(rows)} samples {selected['tasks']}, "
        f"{selected['groups']}/{before['groups']} groups (ratio={ratio}, seed={seed}), "
        f"{sum(map(len, matrix.values())) * len(rows)} predictions -> {dest}",
        flush=True,
    )
    if omni:
        pages = {row["meta"]["parent_page"] for row in rows}
        selection["pages"] = len(pages)
        if args.dry_run:
            missing = sum(not (image_root / page).is_file() for page in pages)
            print(f"{suite}: {len(pages)} selected pages, {missing} missing in {image_root}")
    if args.dry_run:
        return
    record["datasets"][suite] = dict(
        selection,
        before=before,
        selected=selected,
        source_sha256=digest(manifest),
        excluded=[str(p) for p in excludes],
        output=str(dest),
    )
    snapshot = dest / "manifest.jsonl"
    if snapshot.exists():
        previous = read_rows(snapshot)
        if omni:
            hashes = {r["sample_id"]: r["meta"]["page_sha256"] for r in previous}
            for row in rows:
                row["meta"]["page_sha256"] = hashes.get(row["sample_id"])
        if previous != rows:
            raise ValueError(f"Inputs changed in {snapshot}. Choose another --output-root")
    if omni and not args.merge_only:
        omnidoc16.materialize(rows, image_root, download)
    if not args.merge_only and not snapshot.exists():
        write_rows(snapshot, rows)
    record["datasets"][suite]["selected_sha256"] = digest(snapshot)
    if not args.prepare_only:
        for name, methods in matrix.items():
            bind_run(dest / name, cfg, name, methods, snapshot, count, args.merge_only)
    return dest, snapshot


def score(manifest, path, baseline, arch, trace, rows, *, archive_only=False, label=None):
    details = {}
    sc = scoring.evaluate(manifest, path, baseline, details=details, progress_label=label)
    preds = {p["sample_id"]: p for p in read_rows(path)}
    if preds.keys() != {r["sample_id"] for r in rows}:
        raise ValueError(f"Unexpected or missing predictions in {path}")
    datasets, tasks, events = breakdown(rows, preds, details, arch, label=label)
    sc["by_dataset"] = datasets
    sc["by_task"] = tasks
    formulas = [s["formula"] for s in details.values() if "formula" in s]
    text = {
        q: [s["ocr"] for s in details.values() if "ocr" in s and s["quadrant"] == q]
        for q in ("Q2_normal_clear", "Q3_degraded_normal")
    }
    sc["provenance"] = trace
    sc["prediction_runs"] = sorted({p.get("experiment_id", "legacy") for p in preds.values()})
    sc["context"] = events
    # BVCE only verifies tables where two or more distinct token sequences remain.
    tables = [p for p in preds.values() if p.get("task") == "table" and "n_candidates" in p]
    if tables:
        sc["bvce"] = dict(
            tables=len(tables),
            verified=sum(p["n_candidates"] > 1 for p in tables),
            accepted=sum(p["selected"] != "base" for p in tables),
            selected={k: sum(p["selected"] == k for p in tables) for k in ("base", "dsha", "oacd")},
        )
    sc["text_cer"] = {k: sum(v) / len(v) if v else None for k, v in text.items()}
    sc["Q_formula"] = dict(
        n=len(formulas),
        exact=formulas.count(0),
        canon_cer=sum(formulas) / len(formulas) if formulas else None,
    )
    sc["at_limit"] = sum(p["at_limit"] for p in preds.values())
    if not archive_only:
        save(path.with_suffix(".score.json"), sc)
    return sc


def summarize(cfg, matrix, suites, count, root, trace, folder, *, existing=None):
    if not hasattr(scoring.compute_teds, "cache_info"):
        scoring.compute_teds = lru_cache(maxsize=8192)(scoring.compute_teds)
    results, tasks, suite_totals = [], [], []
    for dest, manifest in suites:
        suite = str(dest.relative_to(root))
        sample_ratio = cfg["suites"][dest.relative_to(root).parts[0]]["ratio"]
        rows = read_rows(manifest)
        n_groups = len({row["group_id"] for row in rows})
        for name, methods in matrix.items():
            model_dir = dest / name
            if existing is None:
                paths = {m: merge(model_dir, m, rows, count) for m in methods}
            else:
                paths = {m: model_dir / f"{m}.jsonl" for m in methods}
            for method, path in paths.items():
                base = paths["baseline"] if method != "baseline" else None
                sc = score(
                    manifest,
                    path,
                    base,
                    cfg["models"][name]["arch"],
                    trace,
                    rows,
                    archive_only=existing is not None,
                    label=f"{suite} {name}/{method}",
                )
                if existing is not None and existing[suite, name, method] != sc["prediction_runs"]:
                    raise ValueError(
                        f"Prediction runs no longer match the archived summary: {path}"
                    )
                labels = dict(
                    **trace, suite=suite, model=name, method=method, sample_ratio=sample_ratio
                )
                for dataset, metrics in sc["by_dataset"].items():
                    results.append(dict(**labels, dataset=dataset, **metrics))
                tasks.extend(dict(**labels, **item) for item in sc["by_task"])
                q1 = sc["Q1_faithful"]["total"]
                q2 = sc["Q2_normal_clear"]["total"]
                q3 = sc["Q3_degraded_normal"]["total"]
                tbl = sc["Q_table_teds"]["total"]
                speed = sc["Q4_efficiency"]
                suite_totals.append(
                    dict(
                        **trace,
                        prediction_runs=",".join(sc["prediction_runs"]),
                        suite=suite,
                        model=name,
                        method=method,
                        n=len(rows),
                        sample_ratio=sample_ratio,
                        sample_groups=n_groups,
                        spans=q1["spans"],
                        recall=q1["faithful_recall"] if q1["spans"] else None,
                        clear_cer=q2["mean_cer"] if q2["n"] else None,
                        degraded_cer=q3["mean_cer"] if q3["n"] else None,
                        clear_text_cer=sc["text_cer"]["Q2_normal_clear"],
                        degraded_text_cer=sc["text_cer"]["Q3_degraded_normal"],
                        tables=tbl["n"],
                        teds=tbl["mean_teds"],
                        teds_s=tbl["mean_teds_s"],
                        bvce_verified=sc.get("bvce", {}).get("verified"),
                        bvce_accepted=sc.get("bvce", {}).get("accepted"),
                        formulas=sc["Q_formula"]["n"],
                        formula_cer=sc["Q_formula"]["canon_cer"],
                        at_limit=sc["at_limit"],
                        latency_s=speed["mean_latency_s"],
                        ratio=speed["latency_ratio_vs_base"] if base else 1.0,
                    )
                )
    write_reports(folder, trace, results, tasks, suite_totals)
    print(f"{len(results)} dataset comparisons saved in {folder}/summary.csv and summary.md")


def add_adapters(cfg, matrix, lora_root):
    """Each training mode is an additional frozen model, with its own cache and baseline."""
    for name, methods in list(matrix.items()):
        spec = cfg["models"][name]
        if spec["arch"] != "paddle":
            raise ValueError("--lora-root requires Paddle models")
        dirs = sorted((lora_root / name).glob("*/final_adapter"))
        if not dirs:
            raise FileNotFoundError(f"No final adapters in {lora_root / name}")
        for adapter in dirs:
            run = adapter.parent
            trained = load_config(run / "resolved_config.yaml")
            if trained["model"]["path"] != spec["path"]:
                raise ValueError(f"Base model mismatch for {run}")
            key = name + "-" + run.name
            if key in cfg["models"]:
                raise ValueError(f"Duplicate model {key}")
            cfg["models"][key] = dict(
                spec, adapter=str(adapter), training_manifest=str(run / "training.jsonl")
            )
            matrix[key] = methods


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument(
        "--dataset-config", type=Path, help="Overlay dataset paths and sampling settings"
    )
    parser.add_argument("--bench-root", type=Path)
    parser.add_argument(
        "--download-omnidoc16",
        action="store_true",
        help="Download missing pinned OmniDocBench annotations and selected pages",
    )
    parser.add_argument("--manifest", type=Path, help="Override the manifest for one suite")
    parser.add_argument(
        "--image-root", type=Path, help="Resolve image paths relative to this directory"
    )
    parser.add_argument("--ratio", type=float, help="Document group fraction in (0, 1]")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--tag", help="Short experiment label for the run history")
    parser.add_argument("--models", help="Comma-separated model keys")
    parser.add_argument("--suites", help="Comma-separated suite keys")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--methods", help="Comma-separated method keys. Includes baseline.")
    selection.add_argument("--preset", help="Method preset or all")
    parser.add_argument("--limit-per-task", type=int)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument(
        "--lora-root", type=Path, help="Also test <root>/<model>/<mode>/final_adapter"
    )
    parser.add_argument("--gpus")
    parser.add_argument("--no-progress", action="store_true", help="Hide progress bars")
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument("--dry-run", action="store_true")
    stages.add_argument("--prepare-only", action="store_true")
    stages.add_argument("--merge-only", action="store_true")
    args = parser.parse_args()
    if args.no_progress:
        os.environ["OCR_PROGRESS"] = "0"
    # Avoid competing weight-loading bars in worker logs and multi-GPU terminals.
    if not sys.stderr.isatty() or os.environ.get("OCR_PROGRESS") == "0":
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.chdir(ROOT)
    cfg = load_config(args.config)
    defaults = cfg.get("execution", {})
    args.tag = args.tag or defaults.get("tag")
    args.suites = args.suites or defaults.get("suites", "smoke")
    args.models = args.models or defaults.get("models")
    if not args.methods and not args.preset:
        args.methods = defaults.get("methods")
        args.preset = defaults.get("preset", "core")
    if args.limit_per_task is None:
        args.limit_per_task = defaults.get("limit_per_task", 0)
    if not args.gpus:
        args.gpus = os.environ.get("CUDA_VISIBLE_DEVICES", defaults.get("gpus", "0"))
    args.gpus = ",".join(map(str, args.gpus)) if isinstance(args.gpus, list) else str(args.gpus)
    if args.dry_run:
        execute(cfg, args, {}, None)
        return
    stage = "prepare" if args.prepare_only else "merge" if args.merge_only else "evaluate"
    root = args.output_root or Path(cfg["output_root"])
    with record_run(root, stage, args.tag) as (record, folder):
        execute(cfg, args, record, folder)


def execute(cfg, args, record, folder):
    names = configure_data(cfg, args)
    gpus = [v.strip() for v in args.gpus.split(",")]
    if not all(gpus) or len(gpus) != len(set(gpus)) or args.limit_per_task < 0:
        raise ValueError("Use distinct GPU IDs and a nonnegative --limit-per-task")
    matrix = plan(cfg, args.models, args.methods, args.preset)
    if args.lora_root:
        add_adapters(cfg, matrix, args.lora_root)
    if folder:
        execution = dict(
            models=",".join(matrix),
            suites=",".join(names),
            methods=args.methods,
            preset=args.preset,
            gpus=args.gpus,
            limit_per_task=args.limit_per_task,
        )
        active = dict(
            cfg,
            execution=execution,
            output_root=str(args.output_root or cfg["output_root"]),
            suites={key: cfg["suites"][key] for key in names},
            models={key: cfg["models"][key] for key in matrix},
            default_models=list(matrix),
            matrix=matrix,
        )
        files = [args.config, args.dataset_config]
        files.extend(cfg["suites"][key].get("build") for key in names)
        for key, model in active["models"].items():
            if "adapter" in model:
                adapter = Path(model["adapter"])
                link = adapter / "experiment.json"
                if link.is_file():
                    training = json.loads(link.read_text(encoding="utf8"))
                    training_config = adapter.parent / "resolved_config.yaml"
                    if training["config_sha256"] != digest(training_config):
                        raise ValueError(f"Training configuration changed for {adapter}")
                    record.setdefault("training_runs", {})[key] = training
                    files.append(training_config)
        snapshot_config(record, folder, active, files)
        cfg["provenance"] = provenance(record)
    paths = {name: cfg["models"][name]["path"] for name in matrix}
    union = set().union(*matrix.values())
    for name, methods in matrix.items():
        skipped = sorted(union.difference(methods))
        if skipped:
            print(f"{name} incompatible, skipping {', '.join(skipped)}")
    print(json.dumps(dict(gpus=gpus, models=paths, matrix=matrix), indent=2), flush=True)
    record.update(matrix=matrix, gpus=gpus, limit_per_task=args.limit_per_task)
    suites = [prepare(cfg, args, suite, matrix, len(gpus), record) for suite in names]
    if folder:
        save(folder / "experiment.json", record)
    if args.dry_run or args.prepare_only:
        return
    if not args.merge_only:
        if len(gpus) > 1:
            os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        ctx = multiprocessing.get_context("spawn")
        lock = ctx.RLock()
        cfg["output_root"] = str(args.output_root or cfg["output_root"])
        workers = [
            ctx.Process(target=worker, args=(cfg, matrix, suites, i, len(gpus), gpu, lock))
            for i, gpu in enumerate(gpus)
        ]
        try:
            for process in workers:
                process.start()
            for process in workers:
                process.join()
            if any(p.exitcode for p in workers):
                raise SystemExit("Shard failure. Skipping merge. Rerun the same command to resume.")
        finally:
            for process in workers:
                if process.is_alive():
                    process.terminate()
                    process.join()
    root = args.output_root or Path(cfg["output_root"])
    summarize(cfg, matrix, suites, len(gpus), root, provenance(record), folder)
    for filename in REPORTS:
        shutil.copyfile(folder / filename, root / filename)


if __name__ == "__main__":
    main()

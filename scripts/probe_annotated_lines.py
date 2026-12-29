#!/usr/bin/env python3
"""Offline interventions at every public anomaly, regardless of which OCR policy edits it."""

import argparse
import os
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from score_public_mini import paired

from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.experiments.anomaly_probe import compare
from ocr_mech.metrics.faithful import contrast, reading


def run(args):
    from ocr_mech.adapters.context_paddle import ContextPaddle
    from ocr_mech.adapters.ctc import LineCTC

    current = context = ctc = None
    for folder in args.folders:
        manifest = folder.parent / "manifest.jsonl"
        run_config = read(folder / "run.json")
        if digest(manifest) != run_config["manifest_sha256"]:
            raise ValueError("Changed manifest")
        rows = read_rows(manifest)
        if not args.candidates and not all(
            r["source"] == "viscgec" and "canonical" in r for r in rows
        ):
            raise ValueError("Expected VisCGEC handwriting with span labels")
        methods = ["baseline", "line_evidence", "local_evidence"]
        predictions = {m: paired(folder / (m + ".jsonl"), rows) for m in methods}
        cfg = run_config["methods"]["line_evidence"]
        key = (run_config["model"]["path"], cfg["root"], run_config["runtime"]["longest_edge"])
        if key != current:
            context = ctc = None
            context = ContextPaddle(key[0], device=args.device, longest_edge=key[2])
            ctc = LineCTC(key[1], args.device)
            current = key
        report = dict(
            manifest=digest(manifest),
            model=run_config["model"],
            runtime=run_config["runtime"],
            horizon=cfg["horizon"],
            predictions={m: digest(folder / (m + ".jsonl")) for m in methods},
            rows=[],
        )
        for row in rows:
            k = row["sample_id"]
            records = predictions["line_evidence"][k]
            base = predictions["baseline"][k]["pred"]
            for span in records["edits"] if args.candidates else row["spans"]:
                if args.candidates:
                    alt = span["pred"]
                    changes = [i for i, (a, b) in enumerate(zip(base, alt, strict=True)) if a != b]
                    if changes not in ([span["pos"]], [span["pos"], span["pos"] + 1]):
                        raise ValueError("Unexpected edit extent")
                    pair = (changes[0], changes[-1] + 1, alt, base)
                    meta = dict(candidate=alt)
                else:
                    pair = contrast(row, span)
                    observed = {
                        name: reading(pair, v[k]["pred"]) for name, v in predictions.items()
                    }
                    meta = dict(kind=span["type"], observed=observed)
                with Image.open(args.bench_root / row["image"]) as im:
                    result = compare(context, ctc, im.convert("RGB"), pair, cfg["horizon"])
                report["rows"].append(dict(sample_id=k, group_id=row["group_id"], **meta, **result))
                if len(report["rows"]) % 25 == 0:
                    print(folder, len(report["rows"]), flush=True)
        print(
            folder,
            len(report["rows"]),
            "skipped",
            sum("skip" in x for x in report["rows"]),
            flush=True,
        )
        save(
            folder / ("candidate_probe.json" if args.candidates else "annotation_probe.json"),
            report,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument(
        "--bench-root", type=Path, default=os.getenv("OCR_BENCH_ROOT", "data/benchmarks")
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--candidates",
        action="store_true",
        help="Compare the reader's edits against the draft, without annotations",
    )
    run(parser.parse_args())

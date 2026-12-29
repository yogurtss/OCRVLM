"""Re-evaluate the same frozen proposals using probability of a visible character prefix."""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch
from compare_span_rules import PREVIOUS, union, write_results
from PIL import Image

from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.interventions.prefix_mass import STOPS, SurfaceIndex, analyze_line
from ocr_mech.interventions.span_fusion import lattice
from ocr_mech.metrics.faithful import transitions
from ocr_mech.metrics.public_mini import summarize


@torch.inference_mode()
def compare(args, model, suites):
    rows, systems = union(args.matrix, model, suites)
    full = systems["span_fusion"]
    base = systems["baseline"]
    ctx = idx = None
    entries = {}
    for suite in suites:
        folder = args.matrix / suite / model
        cfg = read(folder / "run.json")
        manifest = folder.parent / "manifest.jsonl"
        matrix = read_rows(manifest)
        margin = cfg["methods"]["span_fusion"]["spans"]["margin"]
        path = folder / "character_mass.json"
        stamp = dict(
            manifest=digest(manifest),
            base=digest(folder / "baseline.jsonl"),
            record=digest(folder / "span_fusion.jsonl"),
            implementation=digest(ROOT / "src/ocr_mech/interventions/prefix_mass.py"),
        )
        if path.exists() and not args.refresh:
            blob = read(path)
            if blob["stamp"] != stamp:
                raise ValueError(
                    f"Input or implementation changed for {suite} {model}. Run with --refresh."
                )
            values = blob["rows"]
        else:
            if args.cached:
                raise ValueError(f"Missing {path}")
            if ctx is None:
                ctx = line_context(cfg["model"], cfg["runtime"], args.device)
                idx = SurfaceIndex(ctx.tok)
            values = {}
            for r in matrix:
                k = r["sample_id"]
                if full[k].get("scores"):
                    with Image.open(args.bench_root / r["image"]) as im:
                        values[k] = analyze_line(
                            ctx, idx, im.convert("RGB"), base[k]["pred"], full[k], margin
                        )
            save(path, dict(stamp=stamp, rows=values))
        if set(values) != {r["sample_id"] for r in matrix if full[r["sample_id"]].get("scores")}:
            raise ValueError("Mismatched comparison sample")
        entries.update(values)
        print(model, suite, len(values), flush=True)
    del ctx, idx
    for stop in STOPS:
        systems[stop] = dict(base)
    for k, row in entries.items():
        choices = lattice(base[k]["pred"], full[k]["line_read"], full[k]["regions"])
        for rule, choice in row["chosen"].items():
            systems[rule][k] = dict(full[k], pred=choices[choice])
    edges = [e for r in entries.values() for e in r["edges"]]
    for ref in ("baseline", "span_fusion", "span_first"):
        for rule in (
            ("span_fusion", "span_first", "span_whole", *STOPS) if ref == "baseline" else STOPS
        ):
            s = summarize(rows, systems[ref], systems[rule])
            m = s["metrics"]["CER"]
            t = transitions(rows, base, systems[rule])
            yield dict(
                model=model,
                suites="+".join(suites),
                ref=ref,
                method=rule,
                n=len(rows),
                eligible=len(edges),
                covered=sum(rule in e for e in edges) if rule in STOPS else len(edges),
                ref_cer=m["baseline"],
                cer=m["method"],
                lo=m["ci95"][0],
                hi=m["ci95"][1],
                changes=s["changes"],
                wins=m["wins"],
                losses=m["losses"],
                correct=s["baseline_exact"],
                rescued=s["wrong_to_correct"],
                harmed=s["correct_to_wrong"],
                content_cer=s["metrics"]["content_CER"]["method"],
                aligned_source=t.get("aligned_source"),
                prior_to_source=t.get("prior_to_source"),
                source_lost=t.get("source_lost"),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("matrix", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--models", nargs="+", default=["paddle18", "paddle16", "ovis"])
    p.add_argument(
        "--bench-root", type=Path, default=os.getenv("OCR_BENCH_ROOT", "data/benchmarks")
    )
    p.add_argument("--device", default="cuda")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--cached", action="store_true")
    mode.add_argument("--refresh", action="store_true")
    args = p.parse_args()
    data = []
    for group in (PREVIOUS, ["vis_extent", "hwdb_extent"]):
        for m in args.models:
            data.extend(compare(args, m, group))
    write_results(args.output, data)

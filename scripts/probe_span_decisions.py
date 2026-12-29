"""Compare matched native stopping points and test adjacent pixels on automatic proposals."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path
from statistics import fmean

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from compare_span_rules import PREVIOUS
from score_public_mini import paired

from ocr_mech.adapters.ctc import LineCTC
from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.experiments.span_probe import STOPS, probe
from ocr_mech.interventions.span_fusion import lattice
from ocr_mech.metrics.behavior import distance
from ocr_mech.metrics.public_mini import compact, paired_interval, summarize


def target_summary(cases):
    """Orient by the lower edit distance only after interventions on every candidate."""
    groups = {
        "all": cases,
        "single": [e for e in cases if e["single"]],
        "ink_matched": [e for e in cases if 0.8 <= e.get("ink_ratio", 0) <= 1.25],
        "changed": [e for e in cases if e["toggled"]],
        "proposal_better": [e for e in cases if e["sign"] == 1],
        "proposal_worse": [e for e in cases if e["sign"] == -1],
        "accepted": [e for e in cases if e["selected"]],
        "accepted_better": [e for e in cases if e["selected"] and e["sign"] == 1],
        "accepted_worse": [e for e in cases if e["selected"] and e["sign"] == -1],
        "rejected": [e for e in cases if not e["selected"]],
    }
    for sub, data in groups.items():
        for key in (
            "all",
            "delayed",
            "neither_started",
            "incomplete",
            "unequal_suffix",
            "same_extent",
            "partial",
        ):
            allowed = {"neither_started", "incomplete"} if key == "delayed" else {key}
            valid = [e for e in data if key == "all" or e["coverage"] in allowed]
            if not valid:
                continue
            localized = [e for e in valid if "first" in e]
            paired_rows = [e for e in localized if e["sign"]]
            result = dict(
                subset=sub,
                extent=key,
                total=len(valid),
                located=len(localized),
                tied=len(localized) - len(paired_rows),
                n=len(paired_rows),
                better=sum(e["sign"] > 0 for e in paired_rows),
                groups=len({e["group_id"] for e in paired_rows}),
            )
            for metric in ("first", "full", "delta", "ctc", "abs_first", "abs_full", "abs_delta"):
                series = [e for e in paired_rows if metric != "ctc" or "ctc" in e]
                if not series:
                    continue
                if metric.startswith("abs_"):
                    # Magnitudes alone do not indicate which reading is correct.
                    xs = [
                        abs(e["full"]) - abs(e["first"])
                        if metric == "abs_delta"
                        else abs(e[metric.removeprefix("abs_")])
                        for e in series
                    ]
                else:
                    xs = [
                        e["sign"] * (e["full"] - e["first"] if metric == "delta" else e[metric])
                        for e in series
                    ]
                lo, hi = paired_interval(xs, [e["group_id"] for e in series])
                result.update(
                    {
                        metric: fmean(xs),
                        metric + "_lo": lo,
                        metric + "_hi": hi,
                        metric + "_positive": sum(x > 0 for x in xs),
                    }
                )
                if metric == "ctc":
                    result["ctc_n"] = len(xs)
            yield result


def summaries(rows, samples, systems):
    ref = systems["baseline"]
    for before, after in [("baseline", n) for n in STOPS] + [(n, "lm") for n in STOPS[:-1]]:
        s = summarize(rows, systems[before], systems[after])
        cer = s["metrics"]["CER"]
        yield dict(
            kind="CER",
            ref=before,
            method=after,
            n=len(rows),
            groups=s["groups"],
            before=cer["baseline"],
            after=cer["method"],
            lo=cer["ci95"][0],
            hi=cer["ci95"][1],
            wins=cer["wins"],
            losses=cer["losses"],
            changes=s["changes"],
            correct=s["baseline_exact"],
            rescued=s["wrong_to_correct"],
            harmed=s["correct_to_wrong"],
        )
    for kind in ("right", "single", "reverse_right"):
        cases = [(r["group_id"], e) for r in samples for e in r["neighbors"] if e["kind"] == kind]
        valid = [(g, e) for g, e in cases if "first" in e]
        if not valid:
            continue
        groups = [g for g, _ in valid]
        for method in ("first", "full", "difference"):
            values = [
                e[method] if method != "difference" else e["first"] - e["full"] for _, e in valid
            ]
            lo, hi = paired_interval(values, groups)
            yield dict(
                kind="neighbor",
                ref=kind,
                method=method,
                total=len(cases),
                n=len(valid),
                groups=len(set(groups)),
                after=fmean(values),
                lo=lo,
                hi=hi,
                positive=sum(v > 0 for v in values),
                accepted=sum(e["accepted"] for _, e in valid),
                changes=sum(e["changed"] for _, e in valid),
            )
    for label in (
        "same_extent",
        "unequal_suffix",
        "incomplete",
        "neither_started",
        "partial",
        "multiple",
    ):
        total = sum(x.get("all_original", []).count(label) for x in samples)
        keys = {
            x["sample_id"]
            for x in samples
            if x["changes"]
            and (x["changes"] == [label] or label == "multiple" and len(x["changes"]) > 1)
        }
        if keys:
            sub = [r for r in rows if r["sample_id"] in keys]
            report = summarize(sub, systems["first"], systems["lm"])
            metric = report["metrics"]["CER"]
            extra = dict(
                wins=metric["wins"],
                losses=metric["losses"],
                groups=report["groups"],
                before=metric["baseline"],
                after=metric["method"],
            )
        else:
            extra = {}
        yield dict(
            kind="changed_line", ref="first", method=label, total=total, n=len(keys), **extra
        )
    if len(ref) != len(rows):
        raise ValueError("Repeated samples")


@torch.inference_mode()
def run(args):
    results = []
    targets = []
    for model in args.models:
        ctx = ctc = identity = None
        samples = []
        cases = []
        rows = []
        systems = {key: {} for key in ("baseline", *STOPS)}
        for suite in args.suites:
            folder = args.matrix / suite / model
            cfg = read(folder / "run.json")
            spec = cfg["methods"]["span_fusion"]
            current = (cfg["model"], cfg["runtime"], spec)
            if identity and current != identity:
                raise ValueError("Non-identical models or thresholds")
            identity = current
            manifest = folder.parent / "manifest.jsonl"
            tags = dict(
                manifest=digest(manifest),
                baseline=digest(folder / "baseline.jsonl"),
                span_fusion=digest(folder / "span_fusion.jsonl"),
            )
            if cfg["manifest_sha256"] != tags["manifest"]:
                raise ValueError("Stale manifest")
            batch = read_rows(manifest)
            base = paired(folder / "baseline.jsonl", batch)
            rec = paired(folder / "span_fusion.jsonl", batch)
            output = folder / (
                "span_target_probe.json" if args.target_output else "span_probe.json"
            )
            if args.cached:
                data = read(output)
                if data["identity"] != tags:
                    raise ValueError("Stale diagnostic")
                local = data["rows"]
            else:
                if ctx is None:
                    from ocr_mech.adapters.context_lines import line_context

                    ctx = line_context(cfg["model"], cfg["runtime"], args.device)
                    ctc = LineCTC(spec["root"], args.device)
                local = []
                for row in batch:
                    sid = row["sample_id"]
                    with Image.open(args.bench_root / row["image"]) as im:
                        item = probe(
                            ctx,
                            ctc,
                            im.convert("RGB"),
                            base[sid]["pred"],
                            rec[sid],
                            spec["spans"]["margin"],
                            targets=bool(args.target_output),
                        )
                    local.append(dict(sample_id=sid, group_id=row["group_id"], **item))
                save(output, dict(identity=tags, rows=local))
            for row, x in zip(batch, local, strict=True):
                k = row["sample_id"]
                if k != x["sample_id"] or k in systems["baseline"]:
                    raise ValueError("Sample mismatch")
                pred = base[k]["pred"]
                item = rec[k]
                options = (
                    lattice(pred, item["line_read"], item["regions"])
                    if item.get("scores")
                    else [pred]
                )
                systems["baseline"][k] = base[k]
                for e in x.get("targets", []):
                    gt = compact(row["gt"])
                    a = distance(gt, compact(pred))
                    b = distance(gt, compact(options[e["mask"]]))
                    cases.append(dict(e, group_id=row["group_id"], sign=int(a > b) - int(a < b)))
                for stop, mask in x["decisions"].items():
                    systems[stop][k] = dict(base[k], pred=options[mask])
            print(suite, model, len(local), flush=True)
            rows.extend(batch)
            samples.extend(local)
        del ctx, ctc
        results.extend(
            dict(model=model, suites="+".join(args.suites), **r)
            for r in summaries(rows, samples, systems)
        )
        if args.target_output:
            targets.extend(
                dict(model=model, suites="+".join(args.suites), **r) for r in target_summary(cases)
            )
    write(args.output, results)
    if args.target_output:
        write(args.target_output, targets)


def write(path, results):
    fields = list(dict.fromkeys(k for r in results for k in r))
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for r in results:
            w.writerow({k: round(v, 9) if isinstance(v, float) else v for k, v in r.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("matrix", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--target-output",
        type=Path,
        help="Also blur each automatic edit and an ink-matched control.",
    )
    p.add_argument("--models", nargs="+", default=["paddle18", "paddle16"])
    p.add_argument("--suites", nargs="+", default=PREVIOUS)
    p.add_argument(
        "--bench-root", type=Path, default=os.getenv("OCR_BENCH_ROOT", "data/benchmarks")
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--cached", action="store_true")
    run(p.parse_args())

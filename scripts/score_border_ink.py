#!/usr/bin/env python3
"""Apply the original-pixel ink veto to complete center and window audits."""

import argparse
import csv
from pathlib import Path

from score_dataset_metrics import matrix_data
from score_evidence import DEFAULT_MODELS, load_lines
from ocr_mech.config import read, save
from ocr_mech.metrics.border_ink import compare_lines, replay
from ocr_mech.metrics.dataset_scores import evaluate, compare
from ocr_mech.metrics.form_margins import evaluate as evaluate_forms

ROOT = Path(__file__).resolve().parents[1]
CONTROLS = (
    "baseline",
    "center_prompt",
    "direct_mask",
    "isolated_line",
    "horizontal_always",
    "horizontal_length",
    "center_read",
    "center_isolated",
    "cover_lines",
    "center_both",
)


def score(args, suite, model, inputs):
    data = matrix_data(args.matrix, model, [suite], args.bench, inputs)
    if data is None:
        raise ValueError("Missing input matrix")
    rows, methods = data
    systems = load_lines(args.matrix, [suite], model, methods, inputs)
    outputs = {k: systems[k] for k in CONTROLS if k in systems}
    if not {"baseline", "center_isolated"}.issubset(outputs):
        raise ValueError("Need both masked reads")
    extra = replay(args.bench, rows, systems, methods["center_audit"], methods["window_audit"])
    for name, pred in extra.items():
        for k, r in pred.items():
            for reference in (methods, systems):
                if name in reference and r["pred"] != reference[name][k]["pred"]:
                    raise ValueError(f"{name} replay mismatch at {k}")
    outputs.update(extra)
    if suite in {"double_synthetic", "double_merged", "form_lines"}:
        config = "form_margins" if suite == "form_lines" else "double_rows"
        lock = read(ROOT / "configs/datasets" / (config + ".lock.json"))
        digest = lock.get("frozen", lock)[suite]["sha256"]
        if inputs[str(args.matrix / suite / "manifest.jsonl")] != digest:
            raise ValueError("Manifest changed after freeze")
    if suite.startswith("double_"):
        for level in sorted(set(r["tier"] for r in rows)):
            for result in compare_lines([r for r in rows if r["tier"] == level], outputs):
                yield dict(level=level, **result)
    elif suite == "form_lines":
        for level in ("all", "clear", "neighbor", "partial"):
            subset = [r for r in rows if r["stratum"] == level or level == "all"]
            for result in evaluate_forms(subset, outputs):
                yield dict(level=level, **result)
    else:
        if "center_both" not in systems:
            raise ValueError("Missing hybrid replay")
        baseline = evaluate(rows, outputs["baseline"])
        for method, pred in outputs.items():
            summary = compare(baseline, evaluate(rows, pred), interval=True)
            reference = "center_both" if method == "clipped_both" else "center_isolated"
            rejected = [k for k, r in pred.items() if r["pred"] != outputs[reference][k]["pred"]]
            yield dict(
                level="all",
                method=method,
                changed=sum(r["pred"] != outputs["baseline"][k]["pred"] for k, r in pred.items()),
                diff_parent=len(rejected),
                **summary,
            )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--matrix", type=Path, required=True)
    ap.add_argument("--bench", type=Path, default=Path("data/benchmarks"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--suites", nargs="+", required=True)
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    args = ap.parse_args()
    inputs = {}
    rows = [
        dict(suite=s, model=m, **r)
        for s in args.suites
        for m in args.models
        for r in score(args, s, m, inputs)
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    save(args.output.with_suffix(".inputs.json"), inputs)
    print(len(rows), "paired comparisons")


if __name__ == "__main__":
    main()

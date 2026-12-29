#!/usr/bin/env python3
"""Compare the final reader to the matched historical mini references, including all ties."""

from argparse import ArgumentParser, Namespace
from collections import defaultdict
import csv
from math import isclose
from pathlib import Path

from PIL import Image

from audit_checked_mini import adjusted, batches
import benchmark_checked_mini as bench
from run_hncd_config import load_config
from score_mini_stability import entries
import score_scope_review as frozen
from ocr_mech.config import digest, read, save
from ocr_mech.interventions import scope_review
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs
from ocr_mech.metrics.paired_blocks import holm
from ocr_mech.report.evidence_tables import MODELS, write_table


FAMILIES = {"previous": 21, "review": 30, "revised": 30}


def historical(paths, model, rows, cases, inputs):
    old_rows, methods = frozen.matrix_data(paths.matrix, model, ["mini"], paths.bench, inputs)
    if old_rows != rows:
        raise ValueError("Different mini case order")
    single = [r for r, c in zip(rows, cases, strict=True) if c.kind == "line"]
    raw = methods["baseline"]
    lines = frozen.line_data(paths, model, ["mini"], single, raw, inputs)
    result = {"review": {}, "previous": {}}
    for c in cases:
        k = c.key
        a, b = raw[k], methods["document_evidence"][k]
        if c.kind == "line":
            selected = lines[scope_review.METHODS["line"]][k]["pred"]
            result["previous"][k] = lines["cover_lines"][k]["pred"]
        elif c.kind == "paragraph":
            with Image.open(c.path) as img:
                selected, _ = scope_review.paragraph(
                    img.convert("RGB"), a, b, methods["paragraph_coverage"][k],
                    methods["printed_agreement"][k],
                )
        elif c.kind == "formula":
            selected = scope_review.formula(a, b)
        elif c.kind == "table":
            selected = scope_review.preserve_table(a, b)[0]
        else:
            raise ValueError("Unrecognized crop scope")
        result["review"][k] = selected
        if c.kind != "line" and model in ("paddle18", "paddle16"):
            result["previous"][k] = methods["document_fusion"][k]["pred"]
    root = paths.matrix.parent / "mini-direct"
    record = root / "scores.inputs.json"
    receipt = read(record)
    if receipt["revisions"] != REVISIONS or digest(root/"scores.csv") != receipt["output"]:
        raise ValueError("Stale revised comparison")
    inputs[str(record)] = digest(record)
    old = entries(root, receipt["inputs"], model, cases)
    result["revised"] = {k: v["pred"] for k, v in old["revised"].items()}
    if any(raw[c.key]["pred"] != old["baseline"][c.key]["pred"] for c in cases):
        raise ValueError("Revised baseline disagrees with native historical prediction")
    return result, {c.key: raw[c.key]["pred"] for c in cases}


def matched(groups, reference):
    """A missing method for an entire task is distinct from incomplete predictions."""
    selected = {}
    for k, rows in groups.items():
        present = sum(r["sample_id"] in reference for r in rows)
        if present not in (0, len(rows)):
            raise ValueError("Partial reference within a task")
        if present:
            selected[k] = rows
    if len(reference) != sum(map(len, selected.values())):
        raise ValueError("Unknown or repeated sample")
    return selected


def adjust(results):
    ordered = [r for policy in FAMILIES for r in results[policy]]
    multiple = holm([r["exact"] for r in ordered])
    for row, value in zip(ordered, multiple, strict=True):
        row["p_all"] = float(value)
    for policy, size in FAMILIES.items():
        for row in adjusted(results[policy], size):
            yield dict(reference=policy, **row)


def main(args):
    cfg = load_config(args.config)
    inputs = {str(p): digest(p) for p in (args.config, args.published, __file__, frozen.__file__)}
    upstream = upstream_pairs(args.upstream_root)
    root = args.root
    paths = Namespace(matrix=root/"legacy", lines=root/"history", bench=Path(cfg["bench_root"]))
    rows, cases = bench.roster(paths.bench, inputs, "lock")
    groups = batches(rows, cases, set())
    opts = Namespace(output=root/"checked-direct", device=args.device, split="lock", cached=True)
    with args.published.open(encoding="utf8") as fp:
        saved = [r for r in csv.DictReader(fp) if r["cohort"] == "mini"]
    lookup = {(r["model"], r["dataset"], r["task"]): r for r in saved}
    if len(saved) != 30 or len(lookup) != 30:
        raise ValueError("Missing published comparison")
    targets = {}
    if not args.history_only:
        path = opts.output / "scores.inputs.json"
        note = read(path)
        scores = opts.output / "scores.csv"
        if note["revisions"] != REVISIONS or note["output"] != digest(scores) or note["split"] != "lock":
            raise ValueError("Stale primary comparison")
        inputs[str(path)] = digest(path)
        with scores.open(encoding="utf8") as fp:
            targets = {(r["model"], r["dataset"], r["task"]): float(r["score"])
                       for r in csv.DictReader(fp)}
        if lookup.keys() != targets.keys():
            raise ValueError("New results and prior table cover different tasks")
    comparisons = defaultdict(list)
    for model in MODELS:
        refs, native = historical(paths, model, rows, cases, inputs)
        if args.history_only:
            final = native
        else:
            fresh = {}
            data = bench.inference(opts, cfg, model, cases, fresh)
            if any(note["inputs"][k] != v for k, v in fresh.items()):
                raise ValueError("Changed checked inputs")
            inputs.update(fresh)
            if any(data[k]["original"] != v for k, v in native.items()):
                raise ValueError("History and fresh predictions disagree on the baseline")
            final = {k: v["pred"] for k, v in data.items()}
        for policy, ref in refs.items():
            selected = matched(groups, ref)
            batch = {k: dict(original=v, spaced=v, pred=final[k], pp6=0) for k, v in ref.items()}
            for s in bench.summarize(selected, batch, model, upstream):
                key = (model, s["dataset"], s["task"])
                before = lookup[key]
                after = float(before["baseline"]) if args.history_only else targets[key]
                if (s["metric"] != before["metric"] or s["n"] != int(before["n"])
                        or not isclose(s["baseline"], float(before[policy]), rel_tol=0, abs_tol=1e-12)
                        or not isclose(s["score"], after, rel_tol=0, abs_tol=1e-12)):
                    raise ValueError(f"Inconsistent published endpoints for {key} and {policy}")
                values = {k: v for k, v in s.items() if k not in ("method", "spaced", "pp6_forwards")
                          and not k.startswith("vs_spaced_")}
                values["reference_score"] = values.pop("baseline")
                values["reference_method"] = before[policy+"_method"]
                comparisons[policy].append(values)
        print(model, "matched", flush=True)
    output = list(adjust(comparisons))
    if args.history_only:
        print("Matched", len(output), "previous scores. No checked data used.")
        return
    print(write_table(output, args.output), args.output)
    save(args.output.with_suffix(".inputs.json"), dict(inputs=inputs, output=digest(args.output),
                                                       families=FAMILIES, revisions=REVISIONS))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--upstream-root", type=Path, default=Path("runs/tri_audit/dataset_scores"))
    cli.add_argument("--published", type=Path, default=Path("docs/records/evidence/revisions.csv"))
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/checked-history.csv"))
    cli.add_argument("--history-only", action="store_true")
    main(cli.parse_args())

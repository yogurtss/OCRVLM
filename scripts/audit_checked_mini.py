#!/usr/bin/env python3
"""Recompute the two mini splits after removing shared source documents on both sides."""

from argparse import ArgumentParser, Namespace
from collections import defaultdict
from pathlib import Path

import benchmark_checked_mini as bench
from run_hncd_config import load_config
from ocr_mech.config import digest, read, save
from ocr_mech.data.omnidoc16 import document_id
from ocr_mech.metrics import target_spelling
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs
from ocr_mech.metrics.paired_blocks import holm
from ocr_mech.report.evidence_tables import MODELS, write_table


def source(row):
    if row["source"] in {"omnidocbench_block", "real5_omnidocbench_block"}:
        return "document", document_id(row["group_id"])
    return row["source"], row["group_id"]


def overlap(first, second):
    for key in ("sample_id", "image"):
        if {r[key] for r in first} & {r[key] for r in second}:
            raise ValueError(f"Repeated {key} between mini sets")
    return {source(r) for r in first} & {source(r) for r in second}


def batches(rows, cases, shared, *, paragraphs=False):
    groups = defaultdict(list)
    for r, c in zip(rows, cases, strict=True):
        if r["sample_id"] != c.key:
            raise ValueError("Inconsistent mini order")
        if source(r) not in shared and (not paragraphs or c.kind == "paragraph"):
            groups[r["source"], c.kind].append(r)
    return groups


def adjusted(rows, n):
    if len(rows) != n:
        raise ValueError("Incomplete comparison family")
    raw = [r.pop("exact") for r in rows]
    for r, p, q in zip(rows, raw, holm(raw), strict=True):
        yield dict(r, p_exact=str(p), p=float(p), p_holm=float(q))


def targets(folder, model, rows, cases, data, inputs):
    """Compare final edits to the strict intermediate text inside the same run."""
    items, labels = {}, []
    for row, case in zip(rows, cases, strict=True):
        if row["source"] != "chaos_bench_block":
            continue
        path = folder / model / bench.app.PRIMARY / f"{case.index:03d}.json"
        if digest(path) != inputs[str(path)]:
            raise ValueError("Unverified word edits")
        info = read(path)["result"]
        value = data[case.key]
        if (info["strict"], info["pred"]) != (value["spaced"], value["pred"]):
            raise ValueError("Mismatched word edits")
        items[case.key] = dict(
            texts=dict(baseline=info["strict"], checked=info["pred"]),
            edits=info["carried_changes"] + info["checked_changes"],
        )
        labels.append(row)
    for stats in target_spelling.evaluate(labels, items):
        if stats["method"] == "baseline":
            stats["method"] = "spaced"
        yield dict(model=model, **stats)


def panels(rows, cases, data, model, split, upstream):
    """Export directly measured paired transitions for the offline report."""
    scorer = bench.scoring
    fields = ("dataset", "task", "groups", "n", "method", "reference", "metric", "delta",
              "ci_low", "ci_high", "base_perfect", "perfect", "rescued", "harmed", "wins", "losses")
    for (source_name, kind), items in batches(rows, cases, set()).items():
        names = {"baseline": "original", bench.METHODS[kind]: "pred"}
        if kind == "paragraph":
            names["spaced_check"] = "spaced"
        strategies = {name: {r["sample_id"]: dict(pred=data[r["sample_id"]][field]) for r in items}
                      for name, field in names.items()}
        pairs = [("baseline", m, m != "baseline") for m in strategies]
        ds = (scorer.DATASETS | scorer.LOCAL)[source_name]
        pair = upstream if ds in (scorer.OMNI, scorer.REAL) else scorer.matrix_pair
        for v in scorer.measure(items, strategies, pair, pairs):
            if v["method"] == "baseline":
                v.update(ci_low=0.0, ci_high=0.0)
            yield dict(cohort="checked_" + split, model=model, protocol="direct",
                       score=v[v["metric"]], **{k: v[k] for k in fields})


def cached(cfg, args, split, rows, cases, excluded, upstream, sources):
    folder = args.root / ("checked-dev" if split == "dev" else "checked-direct")
    note = folder / "scores.inputs.json"
    receipt = read(note)
    if (receipt["split"] != split or receipt["revisions"] != REVISIONS
            or receipt["output"] != digest(folder / "scores.csv")):
        raise ValueError("Earlier score or split changed")
    sources[str(note)] = digest(note)
    inputs = {}
    opts = Namespace(output=folder, device=args.device, split=split, cached=True)
    distinct = batches(rows, cases, excluded)
    paragraphs = batches(rows, cases, set(), paragraphs=True)
    restricted, additions, words, display = [], [], [], []
    for model in MODELS:
        data = bench.inference(opts, cfg, model, cases, inputs)
        display.extend(panels(rows, cases, data, model, split, upstream))
        restricted.extend(bench.summarize(distinct, data, model, upstream))
        from_strict = {key: dict(item, original=item["spaced"]) for key, item in data.items()}
        for result in bench.summarize(paragraphs, from_strict, model, upstream):
            if result["delta"] != result["vs_spaced_delta"]:
                raise ValueError("Incremental comparison has the wrong reference")
            result.pop("baseline")
            additions.append({k: v for k, v in result.items() if not k.startswith("vs_spaced_")})
        words.extend(targets(folder, model, rows, cases, data, inputs))
    if any(receipt["inputs"][path] != val for path, val in inputs.items()):
        raise ValueError("Different input or prediction")
    sources.update(inputs)
    return dict(distinct=adjusted(restricted, 30), increment=adjusted(additions, 12),
                targets=words, panels=display)


def run(args):
    cfg = load_config(args.config)
    inputs = {str(args.config): digest(args.config), __file__: digest(__file__)}
    panels = {k: bench.roster(Path(cfg["bench_root"]), inputs, k) for k in bench.SPLITS}
    shared = overlap(panels["lock"][0], panels["dev"][0])
    if len(shared) != 3:
        raise ValueError("Unexpected number of shared documents")
    results = defaultdict(list)
    upstream = upstream_pairs(args.upstream_root)
    for split, (rows, cases) in panels.items():
        keep = batches(rows, cases, shared)
        n = sum(map(len, keep.values()))
        if n != {"lock": 353, "dev": 367}[split]:
            raise ValueError("Unexpected retained sample count")
        print(split, len(rows), "retained", n, "groups", len(keep))
        if args.plan:
            continue
        for kind, stats in cached(cfg, args, split, rows, cases, shared, upstream, inputs).items():
            results[kind].extend(dict(split=split, **r) for r in stats)
    if args.plan:
        return
    outputs = {}
    for name, stats in results.items():
        path = args.output / (name + ".csv")
        print(write_table(stats, path), path)
        outputs[name] = digest(path)
    save(args.output / "inputs.json", dict(inputs=inputs, outputs=outputs, revisions=REVISIONS))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/checked-audit"))
    cli.add_argument("--upstream-root", type=Path, default=Path("runs/tri_audit/dataset_scores"))
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--plan", action="store_true")
    run(cli.parse_args())

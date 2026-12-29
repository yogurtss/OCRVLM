#!/usr/bin/env python3
"""Score every paragraph, inspect where it changed and join the verified non-text mini cases."""

from argparse import ArgumentParser, Namespace
from collections import Counter, defaultdict
from pathlib import Path

import benchmark_evidence_mini as mini
import probe_checked as probe
from run_hncd_config import load_config
from score_distributed import manifests, target_rows
import score_expanded_words as previous
from ocr_mech.config import digest, read, save
from ocr_mech.metrics import target_spelling
from ocr_mech.metrics.behavior import distance
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs
from ocr_mech.metrics.paired_blocks import holm
from ocr_mech.report.evidence_tables import MODELS, write_table


def unique(table, data):
    if data.keys() != table.keys() or len(table) != 876:
        raise ValueError("Incomplete distinct panel set")
    for method in probe.METHODS:
        counts = Counter()
        for stamp, r in table.items():
            item = data[stamp]
            orig, pred = (item["texts"][k] for k in (probe.PARENT, method))
            seen = item["verified"][method]
            modified = orig != pred
            if modified and not seen and method in probe.policy.BUDGETS:
                raise ValueError("Changed paragraph not verified")
            counts.update(
                changed=int(modified), verified=seen, checks=item["checks"][method],
                pp6_extra=item["auxiliary_calls"][method], edits=item["added"][method],
                first_checks=item["first_checks"],
            )
            if r["source"] == "chaos_bench_block":
                counts["target_images"] += 1
                counts.update(target_spelling.count(r["spans"], orig, pred, item["edits"][method]))
            else:
                counts["other_images"] += 1
                saved = (distance(r["gt"], orig)-distance(r["gt"], pred)) if modified else 0
                counts.update(other_changed=int(modified), better=int(saved > 0),
                              worse=int(saved < 0), saved=saved)
        if counts["target_images"] != 311 or counts["other_images"] != 565:
            raise ValueError("Different ordinary text selection")
        yield dict(method=method, n=len(data), **counts)


def paragraphs(args, cfg, checked, inputs, plan, pairs, blocks):
    panels = {g: manifests(args.root, Path(cfg["bench_root"]), g, checked) for g in plan["panels"]}
    table = {}
    for group, batch in panels.items():
        for r in batch:
            key = plan["panels"][group][r["sample_id"]]
            if key != digest(checked(Path(cfg["bench_root"]) / r["image"])):
                raise ValueError("Unmatched panel")
            prior = table.setdefault(key, r)
            if ((r["gt"], r.get("spans")) != (prior["gt"], prior.get("spans"))
                    or r["source"] != prior["source"]):
                raise ValueError("Conflicting labels for identical image")
    ref = args.root / "distributed/scores.csv"
    meta = ref.parent / "summary.inputs.json"
    if read(meta)["outputs"]["scores.csv"] != digest(ref):
        raise ValueError("Previous scores changed")
    inputs.update({str(f): digest(f) for f in (ref, meta)})
    remaining = previous.references(ref)
    results, targets, combined = [], [], []
    for model, data in blocks.items():
        combined.extend(dict(model=model, **v) for v in unique(table, data))
        per_group = {}
        for group, rows in panels.items():
            batch = {k: data[s] for k, s in plan["panels"][group].items()}
            per_group[group] = batch
            output = previous.summarize(
                group, rows, batch, pairs, probe.METHODS, probe.policy.PRIMARY,
            )
            for stats in output:
                record = dict(model=model, **stats)
                previous.reconcile(record, remaining)
                results.append(record)
        for group, rows in target_rows(panels).items():
            batch = per_group[group if group != "remainder" else "archive"]
            for method in probe.METHODS:
                row_data = {
                    k: dict(texts=dict(baseline=v["texts"][probe.PARENT], change=v["texts"][method]),
                            edits=v["edits"][method]) for k, v in batch.items()
                }
                _, t = target_spelling.evaluate(rows, row_data)
                if t["nonlocal_output"]:
                    raise ValueError("A target block changed outside the checked words")
                if group != "remainder":
                    match, = [r for r in results if r["model"] == model and r["cohort"] == group
                              and r["dataset"] == "CHAOS-Bench" and r["method"] == method
                              and r["reference"] == probe.PARENT]
                    if (t["labels"], t["official"]) != (match["spans"], match["visible"]):
                        raise ValueError("Substring and location audits disagree")
                targets.append(dict(model=model, cohort=group, **(t | dict(method=method))))
    if remaining:
        raise ValueError("Missing control")
    previous.adjusted(results)
    return dict(scores=results, targets=targets, unique=combined)


def update_cases(cases, parent, panel, data):
    if len(cases) != 375 or len(panel) != 216 or {c.key for c in cases} != parent.keys():
        raise ValueError("Unmatched mini")
    output = {}
    for c in cases:
        k = c.key
        item = parent[k]
        if c.kind != "paragraph":
            if probe.policy.METHODS[c.kind] != mini.read_evidence.METHODS[c.kind]:
                raise ValueError("Changed non-paragraph method")
            output[k] = item
            continue
        v = data[panel[k]]
        primary = probe.policy.PRIMARY
        if (panel[k] != digest(c.path) or not v["verified"][primary]
                or v["texts"]["baseline"] != item["original"]
                or v["texts"][probe.PARENT] != item["pred"]):
            raise ValueError(f"Independent paragraph check failed for {k}")
        output[k] = dict(item, pred=v["texts"][primary], pp6=v["pp6"][primary])
    return output


def benchmark(args, cfg, inputs, plan, pairs, blocks):
    root = args.root / "evidence-mini"
    opts = Namespace(output=root, device=args.device, cached=True)
    control = root / "audit.inputs.json"
    receipt = read(control)
    if digest(root / "audit.csv") != receipt["output"] or receipt["revisions"] != REVISIONS:
        raise ValueError("Different independent mini scores")
    inputs[str(control)] = digest(control)
    inputs[str(root / "audit.csv")] = receipt["output"]
    samples, cases = mini.direct.roster(Path(cfg["bench_root"]), inputs)
    batches = defaultdict(list)
    for r, c in zip(samples, cases, strict=True):
        batches[r["source"], c.kind].append(r)
    results = []
    for model in MODELS:
        pins = {}
        parent = mini.generate(opts, cfg, model, cases, pins)
        if any(receipt["inputs"][p] != val for p, val in pins.items()):
            raise ValueError("Unverified mini input")
        inputs.update(pins)
        data = update_cases(cases, parent, plan["panels"]["mini"], blocks[model])
        systems = {
            method: {k: dict(pred=r[field]) for k, r in data.items()}
            for method, field in [("baseline", "original"), ("revised", "revised"), ("evidence", "pred")]
        }
        for (_, kind), rows in batches.items():
            stats = mini.score(rows, systems, model, kind, pairs)
            if kind == "paragraph":
                stats["method"] = probe.policy.PRIMARY
            stats["pp6_forwards"] = sum(data[r["sample_id"]]["pp6"] for r in rows)
            results.append(stats)
    if len(results) != 30 or sum(r["n"] for r in results) != 1125:
        raise ValueError("Missing mini task")
    values = [s.pop("exact") for s in results]
    for row, p, q in zip(results, values, holm(values), strict=True):
        row.update(p_exact=str(p), p=float(p), p_holm=float(q))
    return dict(mini=results)


def run(args):
    source = args.output / "inputs.json"
    receipt = read(source)
    files = (source, __file__, probe.__file__, previous.__file__, mini.__file__,
             target_spelling.__file__)
    inputs = {str(f): digest(f) for f in files}
    if receipt["driver"] != digest(probe.__file__):
        raise ValueError("Different driver")

    def checked(path):
        code = inputs[str(path)] = digest(path)
        if receipt["inputs"][str(path)] != code:
            raise ValueError(f"Changed reading at {path}")
        return path

    plan = read(checked(args.output / "plan.json"))
    cfg = load_config(checked(args.config))
    blocks = {m: read(checked(args.output / m / "blocks.json")) for m in MODELS}
    pairs = upstream_pairs(args.upstream_root)
    if args.mini:
        scores = benchmark(args, cfg, inputs, plan, pairs, blocks)
    else:
        scores = paragraphs(args, cfg, checked, inputs, plan, pairs, blocks)
    results = {}
    for filename, records in scores.items():
        path = args.output / (filename+".csv")
        print(write_table(records, path), filename)
        results[filename] = digest(path)
    meta = "mini.inputs.json" if args.mini else "summary.inputs.json"
    save(args.output / meta, dict(inputs=inputs, outputs=results, revisions=REVISIONS))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument("--root", type=Path, default=Path("runs/evidence"))
    parser.add_argument("--output", type=Path, default=Path("runs/evidence/checked"))
    parser.add_argument("--upstream-root", type=Path, default=Path("runs/tri_audit/dataset_scores"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--mini", action="store_true")
    run(parser.parse_args())

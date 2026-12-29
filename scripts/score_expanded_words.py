#!/usr/bin/env python3
"""Audit new proposals on complete panels and on uniquely attributable spelling changes."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
from math import isclose
from pathlib import Path

import probe_expanded_words as probe
from read_expanded import METHODS, PARENT, PRIMARY
from run_hncd_config import load_config
from score_distributed import manifests, target_rows
from score_mini_stability import grouped_gain
from ocr_mech.config import digest, read, save
from ocr_mech.metrics import paired_blocks, target_spelling
from ocr_mech.metrics.dataset_scores import DATASETS, OMNI, REAL, evaluate, matrix_pair
from ocr_mech.metrics.evidence import measure
from ocr_mech.metrics.mini_cases import LOCAL, evaluate_cases
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs
from ocr_mech.report.evidence_tables import MODELS, write_table


def strict_scores(rows, items, methods):
    """Count all changes from the original VLM, then only those new to this extension."""
    for ref in ("baseline", PARENT):
        for method in ([PARENT] if ref == "baseline" else []) + list(methods):
            pairs = {}
            for r in rows:
                k = r["sample_id"]
                d = items[k]
                edits = d["edits"][method] if isinstance(d["edits"], dict) else d["edits"]
                if ref == PARENT:
                    edits = [e for e in edits if "support" in e]
                pairs[k] = dict(texts={"baseline": d["texts"][ref], method: d["texts"][method]},
                                edits=edits)
            _, result = target_spelling.evaluate(rows, pairs)
            if ref == PARENT and result["nonlocal_output"]:
                raise ValueError("New outputs must be recoverable from the proposed letter edits")
            yield dict(reference=ref, **result)


def incremental(batch, systems, pair, name):
    source = batch[0]["source"]
    calc = evaluate_cases if source in LOCAL else evaluate
    a, _, before = calc(batch, systems[PARENT], pair)
    _, _, after = calc(batch, systems[name], pair)
    test = grouped_gain(before, after, a["metric"], document=a["dataset"] in (OMNI, REAL))
    return dict(sources=test["sources"], paired=test["exact"],
                min_leave_one_out=test["min_leave_one_out"], gain=test["gain"])


def summarize(group, rows, items, pairs, methods=METHODS, primary=PRIMARY):
    groups = defaultdict(list)
    if not rows or len(rows) != len(items) or {r["sample_id"] for r in rows} != items.keys():
        raise ValueError("Mismatched block sets")
    for row in rows:
        groups[(DATASETS | LOCAL)[row["source"]]].append(row)
    for dataset, batch in groups.items():
        data = {r["sample_id"]: items[r["sample_id"]] for r in batch}
        systems = {m: {k: dict(pred=v["texts"][m]) for k, v in data.items()}
                   for m in ("baseline", PARENT, *methods)}
        pair = pairs if dataset in (OMNI, REAL) else matrix_pair
        comparisons = [("baseline", k, True) for k in systems]
        comparisons += [(PARENT, k, True) for k in methods]
        tag = {OMNI: "v16", REAL: "v15"}.get(dataset, "local_crop")
        for v in measure(batch, systems, pair, comparisons):
            ref, name = v["reference"], v["method"]
            if group == "mini" and (ref, name) == (PARENT, primary):
                test = incremental(batch, systems, pair, name)
                sign = 1 if v["metric"] == "visible_rate" else -1
                if not isclose(test["gain"], v["delta"] * sign, abs_tol=1e-13):
                    raise ValueError("Grouped difference does not reproduce primary outcome")
                v.update(test)
            if name in methods:
                for key in ("added", "refused", "offered", "checks", "words", "strips",
                            "auxiliary_calls", "verified", "selected"):
                    if key in next(iter(data.values())):
                        v[key] = sum(d[key][name] if isinstance(d[key], dict) else d[key]
                                     for d in data.values())
            yield dict(cohort=group, protocol=tag, **v)


def references(path):
    previous = {}
    with path.open() as stream:
        for r in csv.DictReader(stream):
            if r["reference"] != "baseline" or r["method"] not in {"baseline", PARENT}:
                continue
            key = tuple(r[x] for x in ("cohort", "dataset", "model", "method"))
            if key in previous:
                raise ValueError("Repeated control")
            previous[key] = r
    return previous


def reconcile(result, earlier):
    if result["reference"] != "baseline" or result["method"] not in {"baseline", PARENT}:
        return
    key = tuple(result[x] for x in ("cohort", "dataset", "model", "method"))
    old = earlier.pop(key)
    for name in ("n", "changed", "wins", "losses", "harmed", "rescued", result["metric"]):
        if abs(float(old[name]) - float(result[name])) > 1e-12:
            raise ValueError(f"Previous result drift in {key} for {name}")


def adjusted(scores):
    tests = [r for r in scores if "paired" in r]
    if len(tests) != 12 or len({(r["dataset"], r["model"]) for r in tests}) != len(tests):
        raise ValueError("Missing mini comparisons")
    corrected = paired_blocks.holm([r["paired"] for r in tests])
    for r, p in zip(tests, corrected, strict=True):
        r.update(p=float(r.pop("paired")), p_holm=float(p))


def run(args, *, driver=probe, methods=METHODS, primary=PRIMARY):
    source = args.output / "inputs.json"
    receipt = read(source)
    if receipt["driver"] != digest(driver.__file__):
        raise ValueError("Different observer")
    files = (source, __file__, target_spelling.__file__, paired_blocks.__file__)
    inputs = {str(f): digest(f) for f in files}

    def checked(path):
        inputs[str(path)] = digest(path)
        if inputs[str(path)] != receipt["inputs"][str(path)]:
            raise ValueError(f"Changed input at {path}")
        return path

    plan = read(checked(args.output / "plan.json"))
    bench = Path(load_config(checked(args.config))["bench_root"])
    panels = {name: manifests(args.root, bench, name, checked) for name in probe.PANELS}
    targets = target_rows(panels)
    pairs = upstream_pairs(args.upstream_root)
    ref = args.root / "distributed/scores.csv"
    meta = ref.parent / "summary.inputs.json"
    inputs.update({str(f): digest(f) for f in (ref, meta)})
    if read(meta)["outputs"]["scores.csv"] != digest(ref):
        raise ValueError("Changed reference scores")
    previous = references(ref)
    scores, audit = [], []
    for model in MODELS:
        outputs = read(checked(args.output / model / "blocks.json"))
        if outputs.keys() != plan["images"].keys():
            raise ValueError("Missing or extra images")
        results = {}
        for group, rows in panels.items():
            index = plan["panels"][group]
            for row in rows:
                if digest(checked(bench / row["image"])) != index[row["sample_id"]]:
                    raise ValueError("Image mismatch")
            entries = {k: outputs[stamp] for k, stamp in index.items()}
            results[group] = entries
            for v in summarize(group, rows, entries, pairs, methods, primary):
                record = dict(model=model, **v)
                reconcile(record, previous)
                scores.append(record)
        for group, rows in targets.items():
            items = results[group if group != "remainder" else "archive"]
            for v in strict_scores(rows, items, methods):
                if group != "remainder":
                    match, = [s for s in scores if s["reference"] == v["reference"]
                              and s["cohort"] == group and s["model"] == model
                              and s["method"] == v["method"] and s["dataset"] == "CHAOS-Bench"]
                    if (v["labels"], v["official"]) != (match["spans"], match["visible"]):
                        raise ValueError("Target audit differs from original metric")
                audit.append(dict(cohort=group, model=model, **v))
        print(model, "matched all panels", flush=True)
    if previous:
        raise ValueError("Missing controls")
    adjusted(scores)
    exported = {}
    for rows, file in ((scores, "scores.csv"), (audit, "targets.csv")):
        dest = args.output / file
        print(write_table(rows, dest), file)
        exported[file] = digest(dest)
    save(args.output / "summary.inputs.json", dict(inputs=inputs, outputs=exported,
                                                 revisions=REVISIONS))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--upstream-root", type=Path, default=Path("runs/tri_audit/dataset_scores"))
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/expanded"))
    run(cli.parse_args())

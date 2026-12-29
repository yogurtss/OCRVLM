#!/usr/bin/env python3
"""Score distributed word checks and audit target locations after inference."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
from pathlib import Path

import probe_distributed as probe
from run_hncd_config import load_config
from score_evidence import SETS
from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.metrics import target_spelling
from ocr_mech.metrics.dataset_scores import DATASETS, OMNI, REAL, matrix_pair
from ocr_mech.metrics.evidence import measure
from ocr_mech.metrics.mini_cases import LOCAL, archive_groups
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs
from ocr_mech.report.evidence_tables import MODELS, write_table


OLD = ("baseline", "review", "block_check", "local_first", "spaced_check", "printed_first")


def manifests(root, bench, cohort, checked):
    old = probe.prior.previous
    if cohort == old.EXTRA:
        return read_rows(checked(bench / "sibling_blocks/manifest.jsonl"))
    path = root / old.FOLDERS[cohort]
    rows = [r for suite in SETS[cohort] for r in read_rows(checked(path / suite / "manifest.jsonl"))]
    if cohort == "archive":
        rows = archive_groups(rows)
    return [r for r in rows if r["task"] == "text" and r["granularity"] == "block"]


def summarize(rows, items, pairs):
    if (len(rows) != len(items) or not rows
            or {r["sample_id"] for r in rows} != items.keys()):
        raise ValueError("Unmatched paragraphs")
    groups = defaultdict(list)
    for row in rows:
        groups[(DATASETS | LOCAL)[row["source"]]].append(row)
    for dataset, batch in groups.items():
        systems = defaultdict(dict)
        for row in batch:
            k = row["sample_id"]
            for method, text in items[k]["texts"].items():
                systems[method][k] = dict(pred=text)
        comparisons = [("baseline", k, True) for k in systems]
        comparisons += [("local_first", k, True) for k in probe.POLICIES if k != "local_first"]
        comparisons += [(k, probe.PRIMARY, True) for k in
                        ("outside", "block_check", "printed_first", "spaced_check")]
        comparisons += [("spaced_check", "two_trim", True), ("distributed", "distributed_trim", True)]
        scorer = pairs if dataset in (OMNI, REAL) else matrix_pair
        for entry in measure(batch, systems, scorer, comparisons):
            m = entry["method"]
            work = {}
            if m in probe.POLICIES:
                work = {key: sum(items[r["sample_id"]][key][m] for r in batch)
                        for key in ("costs", "refused")}
                work["blocks_read"] = sum(items[r["sample_id"]]["costs"][m] > 0 for r in batch)
            yield dict(**work, **entry)


def reconcile(result, earlier):
    if result["reference"] != "baseline" or result["method"] not in OLD:
        return
    key = tuple(result[x] for x in ("cohort", "dataset", "model", "method"))
    old = earlier.pop(key)
    for name in ("n", "changed", "wins", "losses", "harmed", "rescued", result["metric"]):
        if abs(float(old[name]) - float(result[name])) > 1e-12:
            raise ValueError(f"Historical result drift in {key} for {name}")


def target_rows(sets):
    chaos = {g: [r for r in rows if r["source"] == "chaos_bench_block"]
             for g, rows in sets.items()}
    mini = {r["sample_id"]: r for r in chaos["mini"]}
    archive = {r["sample_id"]: r for r in chaos["archive"]}
    if len(mini) != 88 or len(archive) != 208 or not mini.keys() <= archive.keys():
        raise ValueError("Expected unchanged overlapping archive")
    for k, row in mini.items():
        if (row["spans"], row["image"]) != (archive[k]["spans"], archive[k]["image"]):
            raise ValueError("Archive targets changed")
    remainder = [r for k, r in archive.items() if k not in mini]
    siblings = chaos["sibling_blocks"]
    if len(siblings) != 103 or archive.keys() & {r["sample_id"] for r in siblings}:
        raise ValueError("Unexpected additional block")
    return dict(mini=chaos["mini"], archive=chaos["archive"],
                remainder=remainder, sibling_blocks=siblings)


def run(args):
    meta = args.output / "inputs.json"
    record = read(meta)
    if record["driver"] != digest(probe.__file__):
        raise ValueError("Different observer")
    files = (meta, __file__, target_spelling.__file__)
    inputs = {str(k): digest(k) for k in files}

    def checked(file):
        inputs[str(file)] = digest(file)
        if inputs[str(file)] != record["inputs"][str(file)]:
            raise ValueError(f"Changed source {file}")
        return file

    bench = Path(load_config(checked(args.config))["bench_root"])
    pairs = upstream_pairs(args.upstream_root)
    sets = {g: manifests(args.root, bench, g, checked) for g in probe.prior.COHORTS}
    spelling = target_rows(sets)
    earlier = {}
    with checked(args.root / "spaced-blocks/scores.csv").open() as stream:
        for r in csv.DictReader(stream):
            if r["reference"] == "baseline" and r["method"] in OLD:
                key = tuple(r[x] for x in ("cohort", "dataset", "model", "method"))
                if key in earlier:
                    raise ValueError("Repeated control")
                earlier[key] = r
    scores, audit = [], []
    for m in MODELS:
        seen = {}
        for g, rows in sets.items():
            items = read(checked(args.output / m / (g + ".json")))
            for r in rows:
                k = r["sample_id"]
                if items[k]["stamp"] != record["inputs"][str(bench / r["image"])]:
                    raise ValueError("Image identity mismatch")
            seen[g] = items
            for v in summarize(rows, items, pairs):
                entry = dict(cohort=g, model=m, **v)
                reconcile(entry, earlier)
                scores.append(entry)
        if any(v != seen["archive"][k] for k, v in seen["mini"].items()):
            raise ValueError("Mini inputs were not reused exactly")
        for group, rows in spelling.items():
            data = seen[group if group != "remainder" else "archive"]
            for v in target_spelling.evaluate(rows, data):
                if group != "remainder":
                    match, = [s for s in scores if s["reference"] == "baseline"
                              and s["cohort"] == group and s["model"] == m
                              and s["method"] == v["method"] and s["dataset"] == "CHAOS-Bench"]
                    if (v["labels"], v["official"]) != (match["spans"], match["visible"]):
                        raise ValueError("Target audit did not reproduce original score")
                audit.append(dict(cohort=group, model=m, **v))
        print(m, "matched all panels", flush=True)
    if earlier:
        raise ValueError("Unmatched historical controls")
    outputs = {}
    for rows, file in [(scores, "scores.csv"), (audit, "targets.csv")]:
        dest = args.output / file
        print(write_table(rows, dest), file)
        outputs[file] = digest(dest)
    save(args.output / "summary.inputs.json", dict(inputs=inputs, outputs=outputs, revisions=REVISIONS))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--upstream-root", type=Path, default=Path("runs/tri_audit/dataset_scores"))
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/distributed"))
    run(cli.parse_args())

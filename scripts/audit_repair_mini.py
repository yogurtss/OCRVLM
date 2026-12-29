#!/usr/bin/env python3
"""Reconcile the repair outputs with prior decoders, target locations and raw paired scores."""

from argparse import ArgumentParser
from pathlib import Path

from audit_checked_mini import adjusted, batches
from audit_marked_letter import slots, known
import benchmark_ocr_repair as current
import compare_archived_decoders as archive
from run_hncd_config import load_config
from ocr_mech.config import digest, read, save
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs
from ocr_mech.report.evidence_tables import MODELS, write_table


SINGLE, COMBINED = current.app.SINGLE, current.app.COMBINED
ARMS = (*known.ARMS, "shape_single", "shape_checked", "templates_single", "templates_checked",
        SINGLE, COMBINED)
TESTS = (
    ("original", SINGLE), ("original", COMBINED), ("pp6_votes", SINGLE), ("pp6_votes", COMBINED),
    ("checked", SINGLE), ("checked", COMBINED), (SINGLE, COMBINED),
    ("templates_single", SINGLE), ("templates_checked", COMBINED),
)
PAIRS = [(name, name) for name in ARMS]+list(TESTS)


def load_outputs(root, split, cases, models, files):
    folder = root/("repair-"+split)
    path = folder/"inputs.json"
    files[str(path)] = digest(path)
    receipt = read(path)
    if receipt["split"] != split or receipt["revisions"] != REVISIONS:
        raise ValueError("Changed split or scoring versions")
    for p, sha in receipt["inputs"].items():
        if sha != digest(p) or files.setdefault(p, sha) != sha:
            raise ValueError(f"Changed input to the original comparison at {p}")
    for k, sha in receipt["outputs"].items():
        path = folder/(k+".csv")
        if digest(path) != sha:
            raise ValueError("Different prior aggregate")
        files[str(path)] = sha
    observations = {}
    for model in models:
        path = folder/(model+".json")
        if files[str(path)] != digest(path):
            raise ValueError("Changed final readings")
        rows = read(path)
        if rows.keys() != {c.key for c in cases}:
            raise ValueError("Unexpected set of cases")
        observations[model] = rows
    return observations


def alternatives(record, scope):
    single, joint = record["single"], record["combined"]
    result = dict(baseline=single["source"], checked=joint["source"])
    result[SINGLE], result[COMBINED] = single["pred"], joint["pred"]
    if scope != "paragraph" and (result["baseline"] != result[SINGLE] or result["checked"] != result[COMBINED]):
        raise ValueError("Letter checks modified another task")
    return result


def positions(previous, records):
    result = {}
    for key, prior in previous.items():
        row = records[key]
        entry = dict(prior)
        for label, start, method in [("single", "original", SINGLE), ("combined", "checked", COMBINED)]:
            r = row[label]
            if r["source"] != prior[start]:
                raise ValueError("Inconsistent paragraph reference")
            suffix = "single" if label == "single" else "checked"
            entry[method] = r["pred"]
            entry["templates_"+suffix] = r["templated"]
            entry["shape_"+suffix] = r["shaped"]
        if entry.keys() != set(ARMS):
            raise ValueError("Unpaired positioning methods")
        result[key] = entry
    return result


def compare_locations(args, cfg, files):
    scores, letter = [], []
    for split in current.bench.SPLITS:
        root = Path(cfg["bench_root"])
        samples, notes = known.roster(root, split, files)
        rows = [r for r, _ in samples]
        _, cases = current.bench.roster(root, files, split)
        observations = load_outputs(args.root, split, cases, MODELS, files)
        group = []
        for model, records in observations.items():
            old = known.predictions(args.root, samples, split, model, files)
            data = positions(old, records)
            pairs = slots.nearby.evaluate(rows, notes, data, PAIRS)
            group.extend(dict(split=split, model=model, **t) for t in pairs)
            letter.extend(dict(split=split, model=model, **t) for t in slots.summarize(rows, notes, data, ARMS))
        scores.extend(slots.nearby.adjusted(group, len(TESTS)*len(MODELS)))
    return dict(words=scores, letters=letter)


def panels(args, cfg, files):
    scores = current.bench.scoring
    upstream = upstream_pairs(args.upstream_root)
    fields = ("dataset", "task", "groups", "n", "method", "reference", "metric", "delta",
              "ci_low", "ci_high", "base_perfect", "perfect", "rescued", "harmed", "wins", "losses")
    results = []
    for split in current.bench.SPLITS:
        rows, cases = current.bench.roster(Path(cfg["bench_root"]), files, split)
        groups = batches(rows, cases, set())
        observations = load_outputs(args.root, split, cases, MODELS, files)
        for model, data in observations.items():
            for (source, kind), items in groups.items():
                dataset = (scores.DATASETS | scores.LOCAL)[source]
                pair = upstream if dataset in (scores.OMNI, scores.REAL) else scores.matrix_pair
                names = ("baseline", "checked", SINGLE, COMBINED) if kind == "paragraph" else ("baseline", COMBINED)
                keys = [r["sample_id"] for r in items]
                output = {k: alternatives(data[k], kind) for k in keys}
                strategies = {m: {k: dict(pred=output[k][m]) for k in keys} for m in names}
                requests = [("baseline", m, m != "baseline") for m in names]
                for v in scores.measure(items, strategies, pair, requests):
                    if v["method"] == "baseline":
                        v.update(ci_low=0., ci_high=0.)
                    results.append(dict(cohort="repair_"+split, model=model, protocol="direct",
                                        score=v[v["metric"]], **{k: v[k] for k in fields}))
    return dict(panels=results)


def previous_decoders(args, cfg, files):
    if digest(archive.INDEX) != archive.PIN:
        raise ValueError("Unexpected legacy index")
    files[str(archive.INDEX)] = archive.PIN
    index = read(archive.INDEX)
    rows, cases = current.bench.roster(Path(cfg["bench_root"]), files, "lock")
    groups = batches(rows, cases, set())
    outputs = load_outputs(args.root, "lock", cases, archive.MODELS, files)
    upstream = upstream_pairs(args.upstream_root)
    comparisons = {k: [] for k in ("single", "combined")}
    for model in archive.MODELS:
        priors = archive.baselines(args, rows, model, files, index)
        layout = {c.key: alternatives(outputs[model][c.key], c.kind) for c in cases}
        if any(z["baseline"] != priors["baseline"][k]["pred"] for k, z in layout.items()):
            raise ValueError("Historical greedy reads do not match")
        for name, method in [("single", SINGLE), ("combined", COMBINED)]:
            for arm in archive.DECODERS:
                data = {k: dict(original=priors[arm][k]["pred"], spaced=u["baseline"], pred=u[method], pp6=0)
                        for k, u in layout.items()}
                for r in current.bench.summarize(groups, data, model, upstream):
                    v = {k: x for k, x in r.items() if k not in ("pp6_forwards", "method")
                         and not k.startswith("vs_spaced_")}
                    v["reference_score"] = v.pop("baseline")
                    v["baseline"] = v.pop("spaced")
                    comparisons[name].append(dict(method=method, reference=arm, **v))
            print(name, model, "against", len(archive.DECODERS), "other decoders", flush=True)
    return {"archive-"+k: list(adjusted(v, 120)) for k, v in comparisons.items()}


def run(args):
    cfg = load_config(args.config)
    scripts = [args.config, __file__, known.__file__, current.__file__, archive.__file__,
               slots.__file__, slots.nearby.__file__]
    files = {str(p): digest(p) for p in scripts}
    fn = dict(archive=previous_decoders, positions=compare_locations, panels=panels)[args.stage]
    result = fn(args, cfg, files)
    outputs = {}
    for k, table in result.items():
        path = args.output/(k+".csv")
        print(write_table(table, path), path)
        outputs[k] = digest(path)
    save(args.output/(args.stage+".inputs.json"), dict(inputs=files, outputs=outputs, revisions=REVISIONS))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--root", type=Path, default=Path("runs/evidence"))
    p.add_argument("--archive", type=Path, default=Path("runs/ds_dcd_lockbox/mini_lock"))
    p.add_argument("--upstream-root", type=Path, default=Path("runs/tri_audit/dataset_scores"))
    p.add_argument("--output", type=Path, default=Path("runs/evidence/repair-audit"))
    p.add_argument("--stage", choices=("positions", "archive", "panels"), required=True)
    run(p.parse_args())

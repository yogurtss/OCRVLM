#!/usr/bin/env python3
"""Read all 375 mini crops through the evidence entry point and score the ten tasks separately."""

from argparse import ArgumentParser
from collections import defaultdict
from copy import deepcopy
import gc
from math import isclose
from pathlib import Path

import torch

import benchmark_frozen_mini as direct
import probe_spaced_blocks
import read_evidence
from run_hncd_config import load_config
from score_mini_stability import entries, grouped_gain
from ocr_mech.config import digest, read, save
from ocr_mech.metrics.dataset_scores import DATASETS, OMNI, REAL, evaluate, matrix_pair
from ocr_mech.metrics.evidence import measure
from ocr_mech.metrics.mini_cases import LOCAL, evaluate_cases
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs
from ocr_mech.metrics.paired_blocks import holm
from ocr_mech.report.evidence_tables import MODELS, write_table


def generate(args, cfg, model, cases, inputs):
    """Only the pixels and task scope reach the model. Return before reading old text."""
    stamp = direct.protocol(cfg, model, args.device)
    folder = args.output / model
    receipt = folder / "settings.json"
    settings = dict(base=stamp, reader=digest(read_evidence.__file__),
                    paragraph=digest(probe_spaced_blocks.__file__), driver=digest(__file__))
    if not receipt.exists() and not args.cached:
        save(receipt, settings)
    if read(receipt) != settings:
        raise ValueError("Changed model, code or runtime")
    inputs[str(receipt)] = version = digest(receipt)
    lines, data = {}, {}
    for kind, baseline in [("line", True), *((k, False) for k in direct.REQUESTS)]:
        reader = None
        batch = [c for c in cases if c.kind == kind]
        request = "baseline" if baseline else "evidence"
        method = "baseline" if baseline else read_evidence.METHODS[kind]
        for i, case in enumerate(batch, 1):
            image = inputs[str(case.path)] = digest(case.path)
            identity = dict(key=case.key, image=image, settings=version, scope=kind, request=request)
            path = folder / request / f"{case.index:03d}.json"
            if not args.cached and not path.exists():
                if reader is None:
                    reader = (
                        direct.FrozenReader(deepcopy(cfg), model, kind, request, args.device)
                        if baseline else read_evidence.EvidenceReader(deepcopy(cfg), model, kind, args.device)
                    )
                result = reader.read(case.path)
                save(path, dict(identity=identity, result=result, digest=direct.fingerprint(result)))
            record = read(path)
            row = record["result"]
            if (record["identity"] != identity or direct.fingerprint(row) != record["digest"]
                    or (row["model"], row["scope"], row["method"], row["requested"])
                    != (model, kind, method, request) or not isinstance(row["pred"], str)):
                raise ValueError(f"Invalid reading for {case.key}")
            if baseline:
                lines[case.key] = row["pred"]
            else:
                origin = lines[case.key] if kind == "line" else row["original"]
                revised = row["revised"] if kind == "paragraph" else row["pred"]
                if (not isinstance(origin, str) or not isinstance(revised, str)
                        or row.get("original", origin) != origin):
                    raise ValueError("Mismatched native or revised reading")
                data[case.key] = dict(original=origin, revised=revised, pred=row["pred"],
                                      pp6=row["pp6_forwards"])
            inputs[str(path)] = digest(path)
            if i % 20 == 0 or i == len(batch):
                print(model, kind, request, i, "of", len(batch), flush=True)
        if reader is not None:
            del reader
            gc.collect()
            if args.device.startswith("cuda"):
                torch.cuda.empty_cache()
    if len(data) != len(cases):
        raise ValueError("Incomplete mini run")
    return data


def reconcile(cases, data, old, independent):
    wanted = {c.key for c in cases if c.kind == "paragraph"}
    if wanted != data.keys() or wanted != independent.keys():
        raise ValueError("Unmatched paragraph selection")
    combined = dict(old["revised"])
    for case in cases:
        k = case.key
        if case.kind != "paragraph":
            if read_evidence.METHODS[case.kind] != direct.revised_review.METHODS[case.kind]:
                raise ValueError("Changed non-paragraph method")
            continue
        new, cache = data[k], independent[k]
        previous = cache["texts"]
        if (cache["stamp"] != digest(case.path)
                or new["original"] != old["baseline"][k]["pred"]
                or new["revised"] != old["revised"][k]["pred"]
                or new["original"] != previous["baseline"]
                or new["revised"] != previous["block_check"]
                or new["pred"] != previous["spaced_check"]):
            raise ValueError(f"Direct and replayed readings disagree for {k}")
        combined[k] = dict(pred=new["pred"])
    return dict(**old, evidence=combined)


def score(rows, systems, model, kind, upstream):
    source = rows[0]["source"]
    document = (DATASETS | LOCAL)[source] in (OMNI, REAL)
    pair = upstream if document else matrix_pair
    calc = evaluate_cases if source in LOCAL else evaluate
    before, after = [calc(rows, systems[k], pair)[2] for k in ("baseline", "evidence")]
    native, revised, new, change = measure(rows, systems, pair, [
        ("baseline", "baseline", False), ("baseline", "revised", False),
        ("baseline", "evidence", True), ("revised", "evidence", True),
    ])
    metric = new["metric"]
    stability = grouped_gain(before, after, metric, document=document)
    sign = 1 if metric in {"teds", "visible_rate"} else -1
    if not isclose(stability["gain"], sign * new["delta"], rel_tol=0, abs_tol=1e-13):
        raise ValueError("Score and source totals disagree")
    fields = "delta ci_low ci_high wins losses changed rescued harmed".split()
    return dict(model=model, scope=kind, method=read_evidence.METHODS[kind],
                dataset=new["dataset"], task=new["task"], n=new["n"], groups=new["groups"],
                metric=metric, baseline=native[metric], revised=revised[metric], score=new[metric],
                **{k: new[k] for k in fields}, **{"vs_revised_" + k: change[k] for k in fields},
                **stability)

def audit(args, cfg, cases, generated, systems, inputs):
    # Compare with two earlier measurements after every image-only run is complete.
    root = args.audit_root / "mini-direct"
    scores = root / "scores.csv"
    note = scores.with_suffix(".inputs.json")
    receipt = read(note)
    pinned = receipt["inputs"]
    replay = args.audit_root / "distributed" / "inputs.json"
    sources = read(replay)["inputs"]
    if (receipt["revisions"] != REVISIONS or digest(scores) != receipt["output"]
            or any(digest(c.path) != pinned[str(c.path)] for c in cases)):
        raise ValueError("Changed mini input, score table or scoring protocol")
    for path in (scores, note, replay):
        inputs[str(path)] = digest(path)
    for model in MODELS:
        settings = root / model / "settings.json"
        source = replay.parent / model / "mini.json"
        if (digest(source) != sources[str(source)] or digest(settings) != pinned[str(settings)]
                or read(settings) != direct.protocol(cfg, model, args.device)):
            raise ValueError("Historical model or word replay changed")
        inputs[str(source)] = digest(source)
        old = entries(root, pinned, model, cases)
        paragraphs = {c.key: generated[model][c.key] for c in cases if c.kind == "paragraph"}
        expected = reconcile(cases, paragraphs, old, read(source))
        if expected != systems[model]:
            raise ValueError("The image-only run disagrees with earlier predictions")


def run(args):
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    if not args.cached and args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    inputs = {str(path): digest(path) for path in
              (args.config, __file__, read_evidence.__file__, probe_spaced_blocks.__file__)}
    samples, cases = direct.roster(Path(cfg["bench_root"]), inputs)
    generated = {m: generate(args, cfg, m, cases, inputs) for m in MODELS}
    systems = {model: {method: {k: dict(pred=item[field]) for k, item in batch.items()}
                       for method, field in (("baseline", "original"), ("revised", "revised"),
                                             ("evidence", "pred"))}
               for model, batch in generated.items()}
    if args.audit_root:
        audit(args, cfg, cases, generated, systems, inputs)
    batches = defaultdict(list)
    for r, c in zip(samples, cases, strict=True):
        batches[r["source"], c.kind].append(r)
    upstream = upstream_pairs(args.upstream_root)
    results = []
    for model in MODELS:
        for (_, scope), rows in batches.items():
            stats = score(rows, systems[model], model, scope, upstream)
            stats["pp6_forwards"] = sum(generated[model][r["sample_id"]]["pp6"] for r in rows)
            results.append(stats)
    if len(results) != 30 or sum(row["n"] for row in results) != 1125:
        raise ValueError("Missing mini task")
    raw = [r.pop("exact") for r in results]
    for row, p, q in zip(results, raw, holm(raw), strict=True):
        row.update(p_exact=str(p), p=float(p), p_holm=float(q))
    dest = args.output / ("audit.csv" if args.audit_root else "scores.csv")
    print(write_table(results, dest), "comparisons on the 375 original crops")
    save(dest.with_suffix(".inputs.json"), dict(inputs=inputs, revisions=REVISIONS, output=digest(dest)))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--audit-root", type=Path, help="Optionally compare with mini-direct and distributed")
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/evidence-mini"))
    cli.add_argument("--upstream-root", type=Path, default=Path("runs/tri_audit/dataset_scores"))
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--cached", action="store_true")
    run(cli.parse_args())

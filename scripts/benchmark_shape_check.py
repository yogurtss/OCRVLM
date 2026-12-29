#!/usr/bin/env python3
"""Run shape checking on a complete existing mini manifest directly from the image files."""

from argparse import ArgumentParser
from collections import defaultdict
from copy import deepcopy
import gc
from pathlib import Path

import torch

from audit_checked_mini import adjusted
import benchmark_checked_mini as bench
import read_shape_check as app
from run_hncd_config import load_config
from ocr_mech.config import digest, read, save
from ocr_mech.metrics import target_spelling
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs
from ocr_mech.report.evidence_tables import MODELS, write_table


METHODS = dict(bench.METHODS, paragraph=app.COMBINED)


def protocol(args, cfg, model):
    prior = bench.runtime(args, cfg, model)
    scripts = [__file__, app.__file__, app.geometry.__file__, app.match.__file__,
               app.match.prior.__file__, app.match.glyphs.__file__]
    return dict(reader=prior, shape={Path(p).name: digest(p) for p in scripts},
                font=digest(args.font), method=app.COMBINED)


def fields(row, scope, raw_line):
    if (raw_line is None) != (scope != "line"):
        raise ValueError("The original single line must be transcribed separately")
    original = row["original"] if raw_line is None else raw_line
    parent, result = row["prior_text"], row["pred"]
    if not all(isinstance(v, str) for v in (original, parent, result)):
        raise ValueError("Incomplete transcription")
    if scope != "paragraph":
        if parent != result or "letters" in row:
            raise ValueError("Changed non-paragraph task")
        changes = []
    else:
        check = row["letters"]
        if (check["before"], check["pred"]) != (parent, result):
            raise ValueError("Inconsistent text in shape check")
        changes = [dict(e, start=e["index"], end=e["index"]+1) for e in check["edits"]]
        if target_spelling.local_changes(parent, result, changes) is None:
            raise ValueError("A local correction cannot replace the whole paragraph")
        if len(changes) != sum(a != b for a, b in zip(parent, result, strict=True)):
            raise ValueError("Unreported or duplicate edit")
    return dict(original=original, checked=parent, pred=result, pp6=row["pp6_forwards"], edits=changes)


@torch.inference_mode()
def run_model(args, cfg, model, cases, inputs):
    folder = args.output/model
    receipt = folder/"settings.json"
    stamp = protocol(args, cfg, model)
    if not receipt.exists() and not args.cached:
        save(receipt, stamp)
    if read(receipt) != stamp:
        raise ValueError("Model, geometry or configuration changed")
    inputs[str(receipt)] = rev = digest(receipt)
    lines, data = {}, {}
    for scope, raw in [("line", True), *((k, False) for k in bench.direct.REQUESTS)]:
        reader = None
        selected = [c for c in cases if c.kind == scope]
        requested = "baseline" if raw else app.COMBINED
        method = "baseline" if raw else METHODS[scope]
        for i, c in enumerate(selected, 1):
            path = folder/requested/f"{c.index:03d}.json"
            if digest(c.path) != inputs[str(c.path)]:
                raise ValueError("Changed crop")
            meta = dict(model=model, scope=scope, requested=requested, method=method,
                        image=inputs[str(c.path)], key=c.key, settings=rev)
            if not args.cached and reader is None and not path.exists():
                if raw:
                    reader = bench.direct.FrozenReader(deepcopy(cfg), model, scope, method, args.device)
                else:
                    reader = app.ShapeReader(deepcopy(cfg), model, scope, args.device, args.font)
            create = None if args.cached else lambda: reader.read(c.path)
            row = bench.read_case(path, meta, create)
            inputs[str(path)] = digest(path)
            if raw:
                lines[c.key] = row["pred"]
            else:
                data[c.key] = fields(row, scope, lines.get(c.key))
            if i % 20 == 0 or i == len(selected):
                print(model, scope, requested, i, "of", len(selected), flush=True)
        if reader is not None:
            del reader
            gc.collect()
            if args.device.startswith("cuda"):
                torch.cuda.empty_cache()
    if len(data) != len(cases):
        raise ValueError("Missing or duplicate cases")
    return data


def summaries(model, groups, data, upstream):
    arms = dict(baseline="original", revised="checked", evidence="pred")
    systems = {k: {p: dict(pred=r[f]) for p, r in data.items()} for k, f in arms.items()}
    for (_, kind), samples in groups.items():
        stats = bench.scoring.score(samples, systems, model, kind, upstream)
        stats.update(method=METHODS[kind],
                     pp6_forwards=sum(data[r["sample_id"]]["pp6"] for r in samples),
                     letters=sum(len(data[r["sample_id"]]["edits"]) for r in samples))
        yield {k.replace("revised", "checked"): v for k, v in stats.items()}


def score(groups, all_data, upstream):
    comparisons, changes, words = [], [], []
    for model, data in all_data.items():
        comparisons.extend(summaries(model, groups, data, upstream))
        texts = {k: v for k, v in groups.items() if k[1] == "paragraph"}
        prior = {p: dict(r, original=r["checked"]) for p, r in data.items()}
        for entry in summaries(model, texts, prior, upstream):
            entry["comparison"] = "checked"
            entry.pop("baseline")
            changes.append({k: v for k, v in entry.items() if not k.startswith("vs_checked_")})
        targets = texts["chaos_bench_block", "paragraph"]
        items = {k: dict(texts=dict(baseline=v["checked"], shape_checked=v["pred"]), edits=v["edits"])
                 for k, v in data.items()}
        for t in target_spelling.evaluate(targets, items):
            ref = "checked" if t["method"] == "baseline" else t["method"]
            words.append(dict(t, model=model, method=ref))
    return dict(scores=list(adjusted(comparisons, 30)), increment=list(adjusted(changes, 12)),
                targets=words)


def run(args):
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    inputs = {str(k): digest(k) for k in (args.config, args.font)}
    rows, cases = bench.roster(Path(cfg["bench_root"]), inputs, args.split)
    groups = defaultdict(list)
    for row, case in zip(rows, cases, strict=True):
        groups[row["source"], case.kind].append(row)
    upstream = upstream_pairs(args.upstream_root)
    if args.plan:
        app.geometry.alphabet(args.font)
        print(args.split, len(rows), len(groups), METHODS)
        for m in MODELS:
            print(m, bench.direct.fingerprint(protocol(args, cfg, m)))
        return
    if not args.cached and args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    data = {m: run_model(args, cfg, m, cases, inputs) for m in MODELS}
    tables = score(groups, data, upstream)
    if sum(r["n"] for r in tables["scores"]) != len(rows)*len(MODELS):
        raise ValueError("Wrong mini denominator")
    outputs = {}
    for name, summary in tables.items():
        path = args.output/(name+".csv")
        print(write_table(summary, path), path)
        outputs[name] = digest(path)
    save(args.output/"summary.inputs.json", dict(inputs=inputs, outputs=outputs,
                                                 revisions=REVISIONS, split=args.split))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--split", choices=bench.SPLITS, default="lock")
    cli.add_argument("--font", type=Path, required=True)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--upstream-root", type=Path, default=Path("runs/tri_audit/dataset_scores"))
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--cached", action="store_true")
    mode.add_argument("--plan", action="store_true")
    args = cli.parse_args()
    if args.output is None:
        args.output = Path("runs/evidence/shape-"+args.split)
    run(args)

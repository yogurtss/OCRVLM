#!/usr/bin/env python3
"""Evaluate the final crop reader directly, with no dependency on earlier experiments."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from copy import deepcopy
import gc
from pathlib import Path

import torch

import benchmark_evidence_mini as scoring
import benchmark_frozen_mini as direct
import read_checked as app
from run_hncd_config import load_config
from ocr_mech.config import digest, read, save
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs
from ocr_mech.metrics.paired_blocks import holm
from ocr_mech.report.evidence_tables import MODELS, write_table

METHODS = dict(app.METHODS, paragraph=app.PRIMARY)
SPLITS = {
    "lock": (direct.REQUESTS, "6e9f92fcda19eeb5f926871d005c0c406f312bbebf03bdf382c1b2b1ecbc2477"),
    "dev": (dict(line=90, paragraph=224, formula=18, table=59),
            "d0cdc47a1924d5961057906e2be69126b9828839c09ac53ca92742d07270d98d"),
}


def roster(root, inputs, split):
    """Keep the two historical splits separate, including their different task sizes."""
    relative = f"mini_suite/mini_paddle_{split}.jsonl"
    path = root / relative
    inputs[str(path)] = digest(path)
    if inputs[str(path)] != read(direct.LOCK)["inputs"][relative]:
        raise ValueError("Changed mini manifest")
    rows = direct.read_rows(path)
    cases = [direct.Request(i, r["sample_id"], root / r["image"],
                            direct.scope(r["task"], r["granularity"])) for i, r in enumerate(rows)]
    counts, identity = SPLITS[split]
    if Counter(c.kind for c in cases) != counts:
        raise ValueError("Missing scope in mini")
    inputs.update({str(c.path): digest(c.path) for c in cases})
    if direct.fingerprint([[c.key, inputs[str(c.path)]] for c in cases]) != identity:
        raise ValueError("Changed mini crop or order")
    return rows, cases


def provenance():
    """Include the stand-alone scripts which implement the extra paragraph checks."""
    modules = (app, app.rank, app.expansion, app.expansion.prior, app.punctuation,
               app.punctuation.previous, app.edges, app.row_end, scoring, scoring.read_evidence)
    files = [Path(__file__), *(Path(m.__file__) for m in modules)]
    return {p.name: digest(p) for p in files}


def read_case(path, identity, generate=None):
    """Each checkpoint belongs to a single crop, method, and frozen runtime."""
    if not path.exists():
        if generate is None:
            raise FileNotFoundError(path)
        row = generate()
        save(path, dict(identity=identity, result=row, digest=direct.fingerprint(row)))
    record = read(path)
    row = record["result"]
    if record["identity"] != identity or record["digest"] != direct.fingerprint(row):
        raise ValueError(f"Stale input or output at {path}")
    if any(row[key] != identity[key] for key in ("scope", "model", "method", "requested")):
        raise ValueError(f"Unexpected reader at {path}")
    if not isinstance(row["pred"], str) or not isinstance(row["pp6_forwards"], int):
        raise ValueError(f"Missing prediction or cost at {path}")
    return row


def contrasts(kind, row, raw_line=None):
    """The line rule can omit native decoding, so measure it in a separate run."""
    if (raw_line is None) != (kind != "line"):
        raise ValueError("Need exactly one native read for a line")
    original = raw_line if kind == "line" else row["original"]
    prior = row["strict"] if kind == "paragraph" else row["pred"]
    if row.get("original", original) != original or not all(
        isinstance(s, str) for s in (original, prior, row["pred"])
    ):
        raise ValueError("Inconsistent original or intermediate prediction")
    return dict(original=original, spaced=prior, pred=row["pred"], pp6=row["pp6_forwards"])


def runtime(args, cfg, model):
    settings = dict(base=direct.protocol(cfg, model, args.device), scripts=provenance(),
                    split=args.split, images=SPLITS[args.split][1])
    settings["base"]["manifest"] = read(direct.LOCK)["inputs"][
        f"mini_suite/mini_paddle_{args.split}.jsonl"
    ]
    return settings


@torch.inference_mode()
def inference(args, cfg, model, cases, inputs):
    folder = args.output / model
    receipt = folder / "settings.json"
    settings = runtime(args, cfg, model)
    if not receipt.exists() and not args.cached:
        save(receipt, settings)
    if read(receipt) != settings:
        raise ValueError(f"Different runtime, reader or weights in {folder}")
    inputs[str(receipt)] = stamp = digest(receipt)
    lines, batch = {}, {}
    for kind, raw in [("line", True), *((k, False) for k in direct.REQUESTS)]:
        group = [c for c in cases if c.kind == kind]
        request = "baseline" if raw else app.PRIMARY
        method = request if raw else METHODS[kind]
        reader = None
        for i, case in enumerate(group, 1):
            file = folder / request / f"{case.index:03d}.json"
            image = digest(case.path)
            if inputs.setdefault(str(case.path), image) != image:
                raise ValueError(f"Image changed during inference at {case.path}")
            who = dict(model=model, scope=kind, requested=request, method=method,
                       image=image, key=case.key, settings=stamp)
            if not args.cached and reader is None and not file.exists():
                reader = (direct.FrozenReader(deepcopy(cfg), model, kind, request, args.device)
                          if raw else app.CheckedReader(deepcopy(cfg), model, kind, args.device))
            item = read_case(file, who, None if args.cached else lambda: reader.read(case.path))
            inputs[str(file)] = digest(file)
            if raw:
                lines[case.key] = item["pred"]
            else:
                batch[case.key] = contrasts(kind, item, lines.get(case.key))
            if i % 20 == 0 or i == len(group):
                print(model, kind, request, i, "of", len(group), flush=True)
        if reader is not None:
            del reader
            gc.collect()
            if args.device.startswith("cuda"):
                torch.cuda.empty_cache()
    if len(batch) != len(cases):
        raise ValueError("Missing or duplicate inputs")
    return batch


def summarize(groups, data, model, pairs):
    # The middle arm of the shared scoring function is the strict two-pass reader here.
    arms = {"baseline": "original", "revised": "spaced", "evidence": "pred"}
    systems = {arm: {k: {"pred": t[field]} for k, t in data.items()} for arm, field in arms.items()}
    for (_, kind), samples in groups.items():
        stats = scoring.score(samples, systems, model, kind, pairs)
        stats["method"] = METHODS[kind]
        stats["pp6_forwards"] = sum(data[r["sample_id"]]["pp6"] for r in samples)
        yield {k.replace("revised", "spaced"): v for k, v in stats.items()}


def run(args):
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    inputs = {str(args.config): digest(args.config)}
    rows, cases = roster(Path(cfg["bench_root"]), inputs, args.split)
    groups = defaultdict(list)
    for row, case in zip(rows, cases, strict=True):
        groups[row["source"], case.kind].append(row)
    pairs = upstream_pairs(args.upstream_root)
    if args.plan:
        print(len(groups), "groups", len(cases), "cases", len(provenance()), "scripts")
        for model in MODELS:
            print(model, direct.fingerprint(runtime(args, cfg, model)))
        return
    if not args.cached and args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    data = {m: inference(args, cfg, m, cases, inputs) for m in MODELS}
    results = [r for model in MODELS for r in summarize(groups, data[model], model, pairs)]
    if len(results) != 30 or sum(r["n"] for r in results) != len(rows) * len(MODELS):
        raise ValueError("Missing task")
    raw = [r.pop("exact") for r in results]
    for r, p, q in zip(results, raw, holm(raw), strict=True):
        r.update(p_exact=str(p), p=float(p), p_holm=float(q))
    target = args.output / "scores.csv"
    print(write_table(results, target), "comparisons", target)
    save(target.with_suffix(".inputs.json"),
         dict(inputs=inputs, revisions=REVISIONS, split=args.split, output=digest(target)))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--split", choices=SPLITS, default="lock")
    cli.add_argument("--output", type=Path)
    cli.add_argument("--upstream-root", type=Path, default=Path("runs/tri_audit/dataset_scores"))
    cli.add_argument("--device", default="cuda:0")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--cached", action="store_true")
    mode.add_argument("--plan", action="store_true")
    args = cli.parse_args()
    if args.output is None:
        args.output = Path("runs/evidence/checked-" + ("direct" if args.split == "lock" else "dev"))
    run(args)

#!/usr/bin/env python3
"""Recheck formula and table changes using CDM and TEDS-S on the 375 original requests."""

from argparse import ArgumentParser
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import compare_archived_decoders as archive
from run_hncd_config import load_config
from score_formula_cdm import runtime_id
from score_mini_stability import entries
from ocr_mech.config import digest, read, save
from ocr_mech.metrics import formula_cdm as cdm
from ocr_mech.metrics.dataset_scores import DATASETS, OMNI, REAL, evaluate
from ocr_mech.metrics.mini_cases import evaluate_cases
from ocr_mech.metrics.omni_upstream import upstream_pairs, REVISIONS
from ocr_mech.report.evidence_tables import MODELS, write_table


def renderer(args):
    """Reuse reviewed CDM results only under the same runtime, TeX environment and font."""
    cdm.init_renderer()
    work = args.root / "cdm"
    strip, render, runtime = cdm.load_cdm(work, args.lock, args.upstream)
    profile = runtime_id(args, runtime)
    stamp = sha256(json.dumps(profile, sort_keys=True).encode()).hexdigest()
    cache = work / "pairs" / stamp
    tmp = Path("runs/evidence/cdm/tmp-archive")
    seen = {}
    if not args.cached:
        tmp.mkdir(parents=True, exist_ok=True)
        for formula, expected in (("x+y=2", 1.0), ("x-y=2", 0.8)):
            if cdm.evaluate(("x+y=2", formula), render, tmp)["f1"] != expected:
                raise RuntimeError("Inconsistent CDM runtime")

    @lru_cache(maxsize=512)
    def score(gt, pred):
        pair = (cdm.normalize(gt, strip), cdm.normalize(pred, strip, prediction=True))
        key = sha256(json.dumps(pair).encode()).hexdigest()
        path = cache / (key + ".json")
        if not path.exists() and not args.cached:
            value = cdm.evaluate(pair, render, tmp)
            save(path, dict(pair=key, profile=stamp, metrics=value))
        row = read(path)
        if row["pair"] != key or row["profile"] != stamp:
            raise ValueError("Unexpected CDM record")
        seen[key] = row["metrics"]
        return row["metrics"]

    return score, dict(renderer=profile, fingerprint=stamp, pairs=seen)


def systems(args, model, rows, cases, files):
    """The final reader and the earlier revision share their table and formula policy."""
    folder = args.root / "mini-direct"
    receipt = folder / "scores.inputs.json"
    files[str(receipt)] = digest(receipt)
    old = read(receipt)
    if old["revisions"] != REVISIONS or digest(folder / "scores.csv") != old["output"]:
        raise ValueError("Changed revision")
    methods = entries(folder, old["inputs"], model, cases)
    if model in archive.MODELS:
        index = archive.INDEX
        files[str(index)] = digest(index)
        if files[str(index)] != archive.PIN:
            raise ValueError("Unexpected archive index")
        original = archive.baselines(args, rows, model, files, read(index))
        if any(methods["baseline"][k]["pred"] != r["pred"] for k, r in original["baseline"].items()):
            raise ValueError("Revision and old baseline disagree")
        methods.update({k: original[k] for k in archive.DECODERS})
    if args.verify_checked:
        cfg = load_config(args.config)
        current = archive.combined(args, cfg, model, cases, files, methods["baseline"])
        if any(methods["revised"][c.key]["pred"] != current[c.key] for c in cases
               if c.kind in ("formula", "table")):
            raise ValueError("Final reader changed a formula or table")
    return methods


def run(args):
    files = {str(k): digest(k) for k in (args.config, __file__, archive.__file__)}
    cfg = load_config(args.config)
    pairs = upstream_pairs(args.upstream)
    score, meta = renderer(args)
    rows, cases = archive.bench.roster(Path(cfg["bench_root"]), files, "lock")
    panels = defaultdict(list)
    for row in rows:
        if row["task"] in ("table", "formula"):
            panels[row["source"], row["task"]].append(row)
    if len(panels) != 5:
        raise ValueError("Missing task")
    formula_rows, table_rows = [], []
    for model in MODELS:
        methods = systems(args, model, rows, cases, files)
        for (source, task), group in panels.items():
            data = DATASETS.get(source)
            if task == "formula":
                observed = {name: [score(r["gt"], out[r["sample_id"]]["pred"]) for r in group]
                            for name, out in methods.items()}
                observed["reference_self"] = [score(r["gt"], r["gt"]) for r in group]
                for values in cdm.summarize(data, [r["group_id"] for r in group], observed):
                    row = dict(model=model, **values)
                    if row["method"] != "reference_self":
                        current = methods[row["method"]]
                        row["edit"] = evaluate(group, current, pairs)[0]["formula_edit"]
                    elif row["cdm"] != 1 or row["failures"]:
                        raise ValueError("CDM reference control failed")
                    # This interval is a bound from replacing failed comparisons by 0 or 1.
                    row["failure_upper"] = row["cdm"] + row["failures"]/row["n"]
                    formula_rows.append(row)
            else:
                for name, out in methods.items():
                    stats = (evaluate(group, out, pairs) if data in (OMNI, REAL)
                             else evaluate_cases(group, out))[0]
                    fields = ("dataset", "n", "groups", "teds", "teds_s")
                    table_rows.append(dict(model=model, method=name, **{k: stats[k] for k in fields}))
    for name, records in (("cdm", formula_rows), ("tables", table_rows)):
        dest = args.output / (name + ".csv")
        print(write_table(records, dest), dest)
        meta[name] = digest(dest)
    save(args.output / "inputs.json", dict(inputs=files, revisions=REVISIONS,
                                           verify_checked=args.verify_checked, **meta))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/archived-structure"))
    cli.add_argument("--archive", type=Path, default=Path("runs/ds_dcd_lockbox/mini_lock"))
    cli.add_argument("--upstream", type=Path, default=Path("runs/tri_audit/dataset_scores"))
    cli.add_argument("--font", type=Path, required=True)
    cli.add_argument("--lock", type=Path, default=Path("configs/datasets/omni_cdm.lock.json"))
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--verify-checked", action="store_true")
    cli.add_argument("--cached", action="store_true")
    run(cli.parse_args())

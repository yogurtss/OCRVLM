#!/usr/bin/env python3
"""Compare controlled in-paragraph spacing edits without another text recognizer."""

from argparse import ArgumentParser
from collections import defaultdict
from copy import deepcopy
import gc
from hashlib import sha256
from pathlib import Path

import torch

import benchmark_checked_mini as bench
from probe_spaced_blocks import memo
import read_paragraph_gaps as single
from run_hncd_config import load_config
from ocr_mech.config import digest, read, save
from ocr_mech.metrics.evidence import measure
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs
from ocr_mech.report.evidence_tables import MODELS, write_table


REPEATS = Path("configs/datasets/repeated_spelling.lock.json")
STUDIES = ("pilot", "lock", "dev")


def pilot(rows, seed, sizes, exclude):
    """Hash the group, then take one crop per page. Do not inspect its words."""
    def rank(key):
        return sha256(f"{seed}/gaps/{key}".encode()).digest()

    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["source"] in sizes and row["sample_id"] not in exclude:
            groups[row["source"]][row["group_id"]].append(row)
    cases = []
    for source, n in sizes.items():
        choices = groups[source]
        if len(choices) < n or n < 1:
            raise ValueError("Insufficient eligible paragraphs")
        for page in sorted(choices, key=rank)[:n]:
            cases.append(min(choices[page], key=lambda r: rank(r["sample_id"])))
    return cases


def roster(args, cfg, inputs):
    root = Path(cfg["bench_root"])
    split = "dev" if args.stage == "pilot" else args.stage
    rows, cases = bench.roster(root, inputs, split)
    result = [r for r, c in zip(rows, cases, strict=True) if c.kind == "paragraph"]
    if args.stage == "pilot":
        inputs[str(REPEATS)] = digest(REPEATS)
        settings = read(REPEATS)
        manifest = settings["inputs"]["sib"]
        src = root / manifest["path"]
        inputs[str(src)] = digest(src)
        if inputs[str(src)] != manifest["digest"]:
            raise ValueError("Unexpected additional passages")
        result = [r for r in result if r["source"] != "chaos_bench_block"]
        result.extend(bench.direct.read_rows(src))
        result = pilot(result, cfg["seed"], dict(chaos_bench_block=24, omnidocbench_block=6,
                                                 real5_omnidocbench_block=6), set(settings["records"]))
    for row in result:
        p = root / row["image"]
        if inputs.setdefault(str(p), digest(p)) != digest(p):
            raise ValueError("Changed paragraph before evaluation")
    if len(result) != dict(pilot=36, lock=216, dev=224)[args.stage]:
        raise ValueError("Unmatched image count")
    return result


@torch.inference_mode()
def predict(args, cfg, model, rows, inputs):
    folder = args.output / args.stage / model
    settings = dict(driver=digest(__file__), reader=digest(single.__file__), stage=args.stage,
                    base=bench.direct.protocol(cfg, model, args.device))
    stamp = folder / "settings.json"
    if not stamp.exists() and not args.cached:
        save(stamp, settings)
    if read(stamp) != settings:
        raise ValueError("Different baseline settings")
    inputs[str(stamp)] = digest(stamp)
    reader, results = None, {}
    for j, row in enumerate(rows):
        key = row["sample_id"]
        path = Path(cfg["bench_root"]) / row["image"]
        item = folder / f"{j:03d}.json"
        identity = dict(key=key, image=inputs[str(path)], settings=inputs[str(stamp)])
        if digest(path) != identity["image"]:
            raise ValueError("Changed image before inference")
        if not item.exists() and reader is None and not args.cached:
            reader = single.GapReader(deepcopy(cfg), model, args.device)
        result = memo(item, identity, lambda: reader.read(path, controls=True), args, inputs)
        if (set(result["decisions"]) != set(single.MODES)
                or result["pred"] != result["decisions"][single.PRIMARY]["pred"]
                or result["forwards"] != 1 + len(result["variants"])
                or (result["variants"] and set(result["variants"]) != set(single.VIEWS))):
            raise ValueError("Missing or unmatched views")
        results[key] = result
        if (j+1) % 6 == 0 or j+1 == len(rows):
            print(model, args.stage, j+1, "of", len(rows), flush=True)
    if len(results) != len(rows):
        raise ValueError("Duplicate case")
    return results


def statistics(rows, results, model, pair):
    ids = [r["sample_id"] for r in rows]
    methods = ("baseline", *single.MODES)
    systems = {"baseline": {k: results[k]["original"] for k in ids}}
    systems.update({m: {k: results[k]["decisions"][m] for k in ids} for m in single.MODES})
    comparisons = [(m, m, False) for m in methods]
    comparisons.extend(("baseline", m, True) for m in single.MODES)
    comparisons.extend(("outside", m, True) for m in (*single.VIEWS[1:], single.PRIMARY))
    panels = list(measure(rows, systems, pair, comparisons))
    direct = {r["method"]: r for r in panels if r["reference"] == r["method"]}
    for values in panels:
        ref, mode = values["reference"], values["method"]
        if mode == ref and ref != "baseline":
            continue
        cols = ("dataset", "n", "groups", "metric", "changed", "wins", "losses", "rescued",
                "harmed", "delta", "ci_low", "ci_high")
        if ref == mode:
            values.update(ci_low=0.0, ci_high=0.0)
        fields = {k: values[k] for k in cols}
        metric = fields["metric"]
        if metric == "visible_rate":
            for name in ("visible", "spans", "both", "prior_only"):
                fields[name] = direct[mode][name]
            fields["restored_hits"] = sum(sum(s["visible"] in systems[mode][row["sample_id"]]["pred"]
                                                and s["visible"] not in systems[ref][row["sample_id"]]["pred"]
                                                for s in row["spans"]) for row in rows)
            fields["lost_hits"] = direct[ref]["visible"] - fields["visible"] + fields["restored_hits"]
        before, after = [r[metric] for r in (direct[ref], direct[mode])]
        changed = sum(len(systems[mode][k].get("edits", [])) for k in ids)
        active = sum(bool(results[k]["variants"]) for k in ids)
        capped = sum(results[k]["variants"].get(mode, {}).get("capped", False) for k in ids)
        if mode == "baseline":
            active = 0
            capped = sum(results[k]["original"]["capped"] for k in ids)
        if mode == single.PRIMARY:
            capped = sum(any(results[k]["variants"].get(v, {}).get("capped", False)
                             for v in single.VIEWS[1:]) for k in ids)
        yield dict(model=model, reference=ref, method=mode, before=before, score=after,
                   substitutions=changed, active=active, capped=capped, **fields)


def run(args):
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    files = {str(args.config): digest(args.config)}
    rows = roster(args, cfg, files)
    groups = defaultdict(list)
    for row in rows:
        groups[row["source"]].append(row)
    print(args.stage, {k: len(v) for k, v in groups.items()},
          sum(len(r["spans"]) for r in groups["chaos_bench_block"]), flush=True)
    if args.plan:
        return
    pair = upstream_pairs(args.upstream_root)
    stats = []
    for model in MODELS:
        records = predict(args, cfg, model, rows, files)
        for source, examples in groups.items():
            score = bench.scoring.matrix_pair if source in bench.scoring.LOCAL else pair
            stats.extend(statistics(examples, records, model, score))
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    path = args.output / args.stage / "scores.csv"
    print(write_table(stats, path), path)
    save(path.with_suffix(".inputs.json"), dict(inputs=files, revisions=REVISIONS, output=digest(path)))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--upstream-root", type=Path, default=Path("runs/tri_audit/dataset_scores"))
    cli.add_argument("--stage", choices=STUDIES, required=True)
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/paragraph-gaps"))
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--cached", action="store_true")
    cli.add_argument("--plan", action="store_true")
    run(cli.parse_args())

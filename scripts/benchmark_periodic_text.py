#!/usr/bin/env python3
"""Does attenuating measured peaks help OCR beyond gain and matched image changes?"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from copy import deepcopy
from fractions import Fraction
from math import comb
from pathlib import Path
from statistics import fmean

from PIL import Image
import torch

from audit_checked_mini import adjusted
import benchmark_checked_mini as bench
from probe_spaced_blocks import memo
import read_periodic_text as reader
from run_hncd_config import load_config
from ocr_mech.config import digest, read, save
from ocr_mech.metrics import dataset_scores as scores
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs
from ocr_mech.report.evidence_tables import MODELS, write_table


optics = reader.rules
MINI = ("lock", "dev")
SIZES = dict(lock=216, dev=224, screen_check=12, screen_repeat=16, public_dev=12, public_test=72)
REFERENCE = ("raw", "contrast", "phase", "smooth")


def mark(inputs, path):
    value = digest(path)
    if inputs.setdefault(str(path), value) != value:
        raise ValueError("Changed input file")
    return value


def manifests(args, cfg, inputs):
    base = Path(cfg["bench_root"])
    for part in SIZES:
        path = (base/"mini_suite"/f"mini_paddle_{part}.jsonl" if part in MINI
                else args.root/"docs"/part/"manifest.jsonl")
        mark(inputs, path)
        rows = {}
        for i, entry in enumerate(bench.direct.read_rows(path)):
            if entry["task"] != "text" or entry["granularity"] != "block":
                continue
            p = base/entry["image"]
            mark(inputs, p)
            with Image.open(p) as im:
                condition = optics.find(im.convert("RGB")).summary()
            rows[i] = (entry, p, condition)
        if len(rows) != SIZES[part] or len({t[0]["sample_id"] for t in rows.values()}) != len(rows):
            raise ValueError(f"Incomplete paragraph set {part}")
        print(part, len(rows), "active", sum(t[2]["active"] for t in rows.values()), flush=True)
        yield part, rows


def stored(args, part, rows, m, inputs):
    if part not in MINI:
        p = args.root/"docs"/part/m/"baseline.jsonl"
        mark(inputs, p)
        records = bench.direct.read_rows(p)
        values = {r["sample_id"]: r["pred"] for r in records}
        if len(values) != len(records):
            raise ValueError("Duplicate baseline")
        return {i: values[row["sample_id"]] for i, (row, _, _) in rows.items()}
    parent = args.root/("checked-dev" if part == "dev" else "checked-direct")/m/"checked"
    values = {}
    for i, (row, path, _) in rows.items():
        p = parent/f"{i:03d}.json"
        mark(inputs, p)
        obj = read(p)
        identity, body = obj["identity"], obj["result"]
        if (identity["key"] != row["sample_id"] or identity["image"] != inputs[str(path)]
                or obj["digest"] != bench.direct.fingerprint(body) or body["model"] != m
                or body["scope"] != "paragraph"):
            raise ValueError("Mismatched baseline")
        values[i] = body["original"]
    return values


def outcomes(part, rows, baseline, m, live, pair):
    groups = defaultdict(list)
    details, counts = [], Counter()
    for i, (row, _, detection) in rows.items():
        if row["source"] not in ("omnidocbench_block", "real5_omnidocbench_block"):
            if detection["active"]:
                raise ValueError("Non-document filter action needs an additional metric")
            continue
        sid = row["sample_id"]
        groups[row["source"]].append((i, row))
        if not detection["active"]:
            continue
        d = live[i]
        v = d["reads"]
        if (set(v) != set(optics.MODES) or d["forwards"] != len(v) or d["selected"] != optics.MAIN
                or d["pred"] != v[optics.MAIN]["pred"] or any(d["info"][k] != t for k, t in detection.items())
                or len({tuple(t["grid"]) for t in v.values()}) != 1):
            raise ValueError("Incomplete treatments")
        counts[i] = int(v["raw"]["pred"] != baseline[i])
        dataset = scores.DATASETS[row["source"]]
        for name in optics.MODES:
            a = v[name]
            errors, size = pair(dataset, "text", row["gt"], a["pred"])
            g = d["info"]["transformations"][name]
            details.append(dict(split=part, model=m, index=i, group=row["group_id"], method=name,
                                key=sid, peak=detection["peak"], pairs=detection["pairs"],
                                contrast=detection["high"]-detection["low"], rms=g["before"],
                                realized=g["after"], clipped=g["clipped"], tokens=a["tokens"],
                                capped=a["capped"], errors=errors, length=size, raw_drift=counts[i]))
    return groups, details, counts


def signs(x):
    wins = sum(v > 1e-12 for v in x)
    losses = sum(v < -1e-12 for v in x)
    n = wins+losses
    mass = sum(comb(n, k) for k in range(min(wins, losses)+1))
    return wins, losses, min(Fraction(1), Fraction(2*mass, 2**n))


def summarize(part, m, source, batch, baseline, live, drift, pair):
    rows = [r for i, r in batch]
    readings = {name: {r["sample_id"]: dict(pred=(live[i]["reads"][name]["pred"] if i in live else baseline[i]))
                       for i, r in batch} for name in optics.MODES}
    data = {k: scores.evaluate(rows, vals, pair) for k, vals in readings.items()}
    values, tests = [], []
    for name in optics.MODES:
        v = scores.compare(data["raw"], data[name])
        v.update(model=m, split=part, method=name, active=sum(i in live for i, _ in batch),
                 capped=sum(live[i]["reads"][name]["capped"] for i, _ in batch if i in live),
                 drift=sum(drift[i] for i, _ in batch),
                 changed=sum(readings[name][k] != r for k, r in readings["raw"].items()))
        values.append(v)
    if part in MINI and source == "real5_omnidocbench_block":
        for ref in REFERENCE:
            a, b = data[ref], data[optics.MAIN]
            z = scores.compare(a, b, interval=True)
            delta = Counter()
            for (k, x, unit), (k2, y, other) in zip(a[2], b[2], strict=True):
                if k != k2 or unit != 1 or other != 1:
                    raise ValueError("Expected paired page scores")
                delta[k] += x-y
            better, worse, p = signs(list(delta.values()))
            drops = [fmean(x-y for (g, x, _), (_, y, _) in zip(a[2], b[2], strict=True) if g != h)
                     for h in delta]
            tests.append(dict(model=m, split=part, reference=ref, method=optics.MAIN,
                              before=a[0]["text_edit"], after=b[0]["text_edit"], improvement=-z["delta"],
                              low=-z["ci_high"], high=-z["ci_low"], groups=len(delta),
                              wins=better, losses=worse, min_leave=min(drops), max_leave=max(drops), exact=p))
    return values, tests


def run(args):
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    inputs = {}
    for p in (args.config, __file__, reader.__file__, optics.__file__, reader.GapReader.read.__code__.co_filename,
              scores.__file__, bench.__file__, bench.direct.__file__):
        mark(inputs, p)
    panels = dict(manifests(args, cfg, inputs))
    models = (args.model,) if args.model else MODELS
    pair = upstream_pairs(args.upstream_root)
    scores_all, details_all, tests_all = [], [], []
    if not args.plan and not args.cached and args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    for m in models:
        folder = args.output/m
        settings = dict(driver=digest(__file__), reader=digest(reader.__file__), optics=digest(optics.__file__),
                        runtime=bench.direct.protocol(cfg, m, args.device))
        note = folder/"settings.json"
        if not args.plan:
            if not note.exists() and not args.cached:
                save(note, settings)
            if read(note) != settings:
                raise ValueError("Mismatched inference settings")
            stamp = mark(inputs, note)
        engine = None
        for part, rows in panels.items():
            baseline = stored(args, part, rows, m, inputs)
            if args.plan:
                continue
            live = {}
            for i, (row, p, stats) in rows.items():
                if not stats["active"]:
                    continue
                path = folder/part/f"{i:03d}.json"
                identity = dict(settings=stamp, image=mark(inputs, p), key=row["sample_id"])
                if not path.exists() and engine is None and not args.cached:
                    engine = reader.Reader(deepcopy(cfg), m, args.device)
                live[i] = memo(path, identity, lambda: engine.read(p, controls=True), args, inputs)
                print(m, part, i, len(live), flush=True)
            groups, choices, drift = outcomes(part, rows, baseline, m, live, pair)
            details_all.extend(choices)
            for source, batch in groups.items():
                values, tests = summarize(part, m, source, batch, baseline, live, drift, pair)
                scores_all.extend(values)
                tests_all.extend(tests)
    if args.plan or args.model:
        return
    out = {}
    for key, table in [("scores", scores_all), ("details", details_all), ("tests", list(adjusted(tests_all, 24)))]:
        p = args.output/(key+".csv")
        print(write_table(table, p), p)
        out[key] = digest(p)
    save(args.output/"inputs.json", dict(inputs=inputs, outputs=out, revisions=REVISIONS))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/periodic"))
    cli.add_argument("--upstream-root", type=Path, default=Path("runs/tri_audit/dataset_scores"))
    cli.add_argument("--device", default="cuda:0")
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--model", choices=MODELS)
    group.add_argument("--cached", action="store_true")
    group.add_argument("--plan", action="store_true")
    run(cli.parse_args())

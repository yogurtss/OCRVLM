#!/usr/bin/env python3
"""Compare complete paragraph requests on a single idle device in counterbalanced order."""

from argparse import ArgumentParser, Namespace
from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from statistics import median
import time

import torch

import benchmark_checked_mini as bench
from run_hncd_config import load_config
from ocr_mech.config import digest, read, save
from ocr_mech.data.omnidoc16 import document_id
from ocr_mech.metrics.frozen_time import ratio_interval
from ocr_mech.report.evidence_tables import MODELS, write_table


SOURCES = ("chaos_bench_block", "omnidocbench_block", "real5_omnidocbench_block")
METHODS = ("baseline", "spaced_check", "checked", "checked_all")


def sample(rows, cases, seed, n=8):
    """Choose distinct document groups within each source before reading any outputs."""
    def rank(k):
        return sha256(f"checked/{seed}/{k}".encode()).digest()

    groups = defaultdict(lambda: defaultdict(list))
    for row, case in zip(rows, cases, strict=True):
        src = row["source"]
        if src in SOURCES and case.kind == "paragraph":
            name = row["group_id"]
            if src != SOURCES[0]:
                name = document_id(name)
            groups[src][name].append(case)
    out = []
    for src in SOURCES:
        if len(groups[src]) < n:
            raise ValueError("Not enough distinct sources")
        for group in sorted(groups[src], key=rank)[:n]:
            case = min(groups[src][group], key=lambda item: rank(item.key))
            out.append((src, group, case))
    if n <= 0 or len({case.key for _, _, case in out}) != 3*n:
        raise ValueError("Empty or repeated timing input")
    return out


def order(index, repeat):
    first = (index + 2*repeat) % len(METHODS)
    return METHODS[first:] + METHODS[:first]


@torch.inference_mode()
def measure(cfg, model, device, selected):
    if not device.startswith("cuda"):
        raise ValueError("This timing study requires a CUDA device")
    torch.cuda.set_device(device)
    torch.manual_seed(cfg["seed"])
    readers = {
        "baseline": bench.direct.FrozenReader(deepcopy(cfg), model, "paragraph", "baseline", device),
        "spaced_check": bench.app.EvidenceReader(deepcopy(cfg), model, "paragraph", device),
    }
    for mode in bench.app.BUDGETS:
        readers[mode] = bench.app.CheckedReader(
            deepcopy(cfg), model, "paragraph", device, method=mode,
        )

    def timed(k, c, repeat):
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = readers[k].read(c.path)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if (result["model"], result["scope"], result["method"]) != (model, "paragraph", k):
            raise ValueError("Wrong reader")
        return dict(key=c.key, repeat=repeat, method=k, seconds=elapsed,
                    pp6=result["pp6_forwards"], text=bench.direct.fingerprint(result["pred"]),
                    raw=bench.direct.fingerprint(result.get("original", result["pred"])))

    for name in METHODS:
        timed(name, selected[0][2], -1)
    values = []
    for repeat in range(2):
        for i, (_, _, case) in enumerate(selected):
            values.extend(timed(k, case, repeat) for k in order(i, repeat))
            if (i+1) % 4 == 0:
                print(model, repeat, i+1, len(selected), flush=True)
    return dict(values=values, gpu=torch.cuda.get_device_name())


def scores(selected, observed, expected):
    items = {(r["key"], r["method"], r["repeat"]): r for r in observed}
    want = {(c.key, k, j) for _, _, c in selected for k in METHODS for j in range(2)}
    if set(items) != want or len(observed) != len(want):
        raise ValueError("Missing or repeated timing request")
    for src in SOURCES:
        matched = [(g, c.key) for s, g, c in selected if s == src]
        for k in METHODS:
            timings, calls, changed, raw, repeat_drift = [], 0, 0, 0, 0
            comparisons = defaultdict(list)
            for g, key in matched:
                a, b = [items[key, k, j] for j in range(2)]
                repeat_drift += (a["text"], a["pp6"]) != (b["text"], b["pp6"])
                for record in (a, b):
                    raw += record["raw"] != expected[key]["baseline"]
                    changed += record["text"] != expected[key][k]
                    calls += record["pp6"]
                    timings.append(record["seconds"])
                    for name in ("baseline", "spaced_check", "checked_all"):
                        ref = items[key, name, record["repeat"]]["seconds"]
                        comparisons[name].append((g, ref, record["seconds"]))
            ratios = {}
            for name, pairs in comparisons.items():
                ratio, lo, hi = ratio_interval(pairs)
                ratios.update({name+"_ratio": ratio, name+"_low": lo, name+"_high": hi})
            yield dict(source=src, method=k, n=len(matched), repeats=2, pp6=calls,
                       mean_s=sum(timings)/len(timings), median_s=median(timings),
                       raw_drift=raw, pred_drift=changed, repeat_drift=repeat_drift, **ratios)


def run(args):
    cfg = load_config(args.config)
    inputs = {str(args.config): digest(args.config), __file__: digest(__file__)}
    rows, cases = bench.roster(Path(cfg["bench_root"]), inputs, "lock")
    selection = sample(rows, cases, cfg["seed"])
    opts = Namespace(split="lock", device=args.device)
    stamp = dict(inputs=inputs, settings=bench.runtime(opts, cfg, args.model))
    if args.plan:
        print(len(selection), "paragraphs", len(selection)*8, "timed requests per model")
        return
    target = args.output.with_suffix(".measurements.json")
    if not args.cached:
        if target.exists():
            raise FileExistsError("Use --cached to rescore an existing timing run")
        save(target, dict(stamp=stamp, **measure(cfg, args.model, args.device, selection)))
    records = read(target)
    if records["stamp"] != stamp:
        raise ValueError("Timing environment changed")
    # Compare all four texts only after the last untimed and timed request.
    source = args.root / "checked"
    receipt = read(source / "inputs.json")
    path = source / args.model / "blocks.json"
    if digest(path) != receipt["inputs"][str(path)]:
        raise ValueError("Changed reference")
    outputs = read(path)
    expected = {
        c.key: {m: bench.direct.fingerprint(outputs[digest(c.path)]["texts"][m]) for m in METHODS}
        for _, _, c in selection
    }
    results = [dict(model=args.model, device=records["gpu"], **r)
               for r in scores(selection, records["values"], expected)]
    print(write_table(results, args.output), "timing comparisons")
    save(args.output.with_suffix(".inputs.json"), dict(observations=digest(target),
         reference=digest(path), output=digest(args.output)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--root", type=Path, default=Path("runs/evidence"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cached", action="store_true")
    parser.add_argument("--plan", action="store_true")
    run(parser.parse_args())

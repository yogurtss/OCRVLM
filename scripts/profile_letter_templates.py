#!/usr/bin/env python3
"""Time the two CPU checks inside actual paragraph transcription requests on one CUDA device."""

from argparse import ArgumentParser, Namespace
from copy import deepcopy
from math import isfinite
import os
from pathlib import Path
from statistics import fmean, median
import time

import torch

import profile_checked as prior
import read_letter_templates as app
from run_hncd_config import load_config
from ocr_mech.config import read, save, digest
from ocr_mech.metrics.frozen_time import ratio_interval
from ocr_mech.report.evidence_tables import MODELS, write_table


BASES = ("original", "checked")
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


class Checkpoint:
    """Record a synchronized return time on one instance. No global model hooks."""

    def __init__(self, delegate, sync):
        self.delegate = delegate
        self.sync = sync
        self.end = None

    def __getattr__(self, attr):
        return getattr(self.delegate, attr)

    def read(self, path):
        result = self.delegate.read(path)
        self.sync()
        self.end = time.perf_counter()
        return result


def observe(reader, path, sync):
    sync()
    start = time.perf_counter()
    result = reader.read(path)
    sync()
    end = time.perf_counter()
    first = reader.reader.reader.end
    second = reader.reader.end
    fingerprint = prior.bench.direct.fingerprint
    return dict(start_s=first-start, geometry_s=second-first, template_s=end-second,
                calls=result["pp6_forwards"], native=fingerprint(result.get("original", result["prior_text"])),
                source=fingerprint(result["prior_text"]), before=fingerprint(result["shaped"]),
                final=fingerprint(result["pred"]))


@torch.inference_mode()
def measure(cfg, args, cases):
    if not args.device.startswith("cuda"):
        raise ValueError("A single CUDA device is required for the generation timings")
    torch.cuda.set_device(args.device)
    torch.manual_seed(cfg["seed"])
    readers = {}
    for name in BASES:
        reader = app.TemplateReader(deepcopy(cfg), args.model, args.device, args.font,
                                    single=(name == "original"))
        reader.reader.reader = Checkpoint(reader.reader.reader, torch.cuda.synchronize)
        reader.reader = Checkpoint(reader.reader, torch.cuda.synchronize)
        readers[name] = reader
    for r in readers.values():
        observe(r, cases[0][2].path, torch.cuda.synchronize)
    measurements = []
    for j in range(2):
        for i, (_, _, c) in enumerate(cases):
            for start in (BASES if (i+j) % 2 == 0 else BASES[::-1]):
                result = observe(readers[start], c.path, torch.cuda.synchronize)
                measurements.append(dict(base=start, key=c.key, repeat=j, **result))
            if i % 4 == 3:
                print(args.model, j, i+1, len(cases), flush=True)
    return dict(records=measurements, gpu=torch.cuda.get_device_name())


def summarize(rows, data, expected):
    items = {(r["key"], r["base"], r["repeat"]): r for r in data}
    want = {(c.key, k, j) for _, _, c in rows for k in BASES for j in range(2)}
    if not want or items.keys() != want or len(data) != len(items):
        raise ValueError("Incomplete or duplicate requests")
    for r in data:
        if not all(isfinite(r[k]) and r[k] > 0 for k in ("start_s", "geometry_s", "template_s")):
            raise ValueError("Invalid timing")
        if r["calls"] < 0 or (r["base"] == "original" and r["calls"]):
            raise ValueError("Unexpected auxiliary reader")
    for source in [*dict.fromkeys(s for s, _, _ in rows), "all"]:
        keys = [(g, c.key) for s, g, c in rows if source in (s, "all")]
        for name in BASES:
            times, steps, ref, added = [], [], [], []
            changes = repeats = calls = 0
            for group, key in keys:
                first = None
                for j in range(2):
                    r = items[key, name, j]
                    truth = expected[key, name]
                    output = {k: r[k] for k in truth}
                    changes += output != truth
                    repeats += first is not None and first != output
                    first = output
                    calls += r["calls"]
                    duration = r["start_s"]+r["geometry_s"]+r["template_s"]
                    times.append(duration)
                    steps.append(r)
                    ref.append((group, items[key, "original", j]["start_s"], duration))
                    added.append((group, r["start_s"], duration))
            ratio, low, high = ratio_interval(ref)
            extra, extra_low, extra_high = ratio_interval(added)
            yield dict(source=source, base=name, n=len(keys), repeats=2, calls=calls,
                       start_s=fmean(t["start_s"] for t in steps),
                       geometry_s=fmean(t["geometry_s"] for t in steps),
                       template_s=fmean(t["template_s"] for t in steps), mean_s=fmean(times),
                       median_s=median(times), ratio=ratio, low=low, high=high,
                       relative=extra, relative_low=extra_low, relative_high=extra_high,
                       drift=changes, repeat_drift=repeats)


def run(args):
    cfg = load_config(args.config)
    files = (args.config, args.font, __file__, prior.__file__, app.__file__, app.rules.__file__,
             app.rules.glyph_neighbors.__file__, app.rules.letter_geometry.__file__, app.shape.__file__,
             app.shape.match.__file__, app.shape.match.prior.__file__)
    sources = {str(k): digest(k) for k in files}
    rows, cases = prior.bench.roster(Path(cfg["bench_root"]), sources, "lock")
    chosen = prior.sample(rows, cases, cfg["seed"])
    opts = Namespace(split="lock", device=args.device)
    env = {k: os.environ.get(k) for k in THREADS}
    if set(env.values()) != {"1"}:
        raise ValueError("Set the OMP, OpenBLAS and MKL thread counts to one")
    stamp = dict(inputs=sources, settings=prior.bench.runtime(opts, cfg, args.model), threads=env)
    if args.plan:
        print(len(chosen), "paragraphs", len(chosen)*4, "timed requests per model")
        return
    path = args.output.with_suffix(".measurements.json")
    if not args.cached:
        if path.exists():
            raise FileExistsError("Use --cached to verify an existing run")
        save(path, dict(stamp=stamp, **measure(cfg, args, chosen)))
    timings = read(path)
    if timings["stamp"] != stamp:
        raise ValueError("Timing inputs have changed")
    parent = args.root/"letter-templates"
    receipt = read(parent/"mini.inputs.json")
    gt = parent/"lock"/(args.model+".json")
    if receipt["inputs"][str(gt)] != digest(gt) or receipt["inputs"][str(args.font)] != digest(args.font):
        raise ValueError("Different reference outputs or font")
    targets = read(gt)
    fingerprint = prior.bench.direct.fingerprint
    expected = {}
    for _, _, c in chosen:
        for name in BASES:
            item = targets[c.key][name]
            expected[c.key, name] = dict(
                native=fingerprint(targets[c.key]["original"]["source"]),
                source=fingerprint(item["source"]), before=fingerprint(item["before"]),
                final=fingerprint(item["results"]["templates"]["pred"]),
            )
    result = [dict(model=args.model, gpu=timings["gpu"], **r)
              for r in summarize(chosen, timings["records"], expected)]
    print(write_table(result, args.output), "timing comparisons")
    save(args.output.with_suffix(".inputs.json"),
         dict(observations=digest(path), output=digest(args.output), reference=digest(gt)))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--font", type=Path, required=True)
    p.add_argument("--root", type=Path, default=Path("runs/evidence"))
    p.add_argument("--output", type=Path, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--cached", action="store_true")
    run(p.parse_args())

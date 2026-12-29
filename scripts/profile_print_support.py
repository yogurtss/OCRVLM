#!/usr/bin/env python3
"""Measure live native generation, word checks and support for the final edits on the same 24 crops."""

from argparse import ArgumentParser, Namespace
from copy import deepcopy
import os
import time
from pathlib import Path

import torch

import profile_letter_templates as timing
import benchmark_registered_mini as suite
import read_print_support as app
from run_hncd_config import load_config
from ocr_mech.config import digest, read, save
from ocr_mech.report.evidence_tables import MODELS, write_table


def expected(chosen, targets):
    fingerprint = timing.prior.bench.direct.fingerprint
    out = {}
    for _, _, c in chosen:
        record = targets[c.key]["texts"]
        for base, label in zip(timing.BASES, ("single", "checked"), strict=True):
            out[c.key, base] = dict(
                native=fingerprint(record["baseline"]),
                source=fingerprint(record["baseline" if label == "single" else "checked"]),
                before=fingerprint(record["residual_"+label]),
                final=fingerprint(record["support_"+label]),
            )
    return out


def time_request(reader, path, start_monitor):
    sync = torch.cuda.synchronize
    sync()
    start = time.perf_counter()
    result = reader.read(path)
    sync()
    end = time.perf_counter()
    early = start_monitor.end
    previous = reader.reader.end
    fp = timing.prior.bench.direct.fingerprint
    return dict(start_s=early-start, earlier_s=previous-early, support_s=end-previous,
                calls=result["pp6_forwards"], native=fp(result.get("original", result["prior_text"])),
                source=fp(result["prior_text"]), before=fp(result["residual_text"]),
                final=fp(result["pred"]))


@torch.inference_mode()
def measure(args, cfg, chosen):
    if not args.device.startswith("cuda"):
        raise ValueError("Live measurement needs a single CUDA device")
    torch.cuda.set_device(args.device)
    torch.manual_seed(cfg["seed"])
    readers, monitors = {}, {}
    for base in timing.BASES:
        r = app.SupportReader(deepcopy(cfg), args.model, "paragraph", args.device, args.font,
                              args.alternative, single=base == "original")
        parent = r
        while not hasattr(parent.reader, "decoder"):
            parent = parent.reader
        monitors[base] = parent.reader = timing.Checkpoint(parent.reader, torch.cuda.synchronize)
        r.reader = timing.Checkpoint(r.reader, torch.cuda.synchronize)
        readers[base] = r
        time_request(r, chosen[0][2].path, monitors[base])
    records = []
    for j in range(2):
        for i, (_, _, c) in enumerate(chosen):
            for base in (timing.BASES if (i+j) % 2 == 0 else timing.BASES[::-1]):
                trace = time_request(readers[base], c.path, monitors[base])
                records.append(dict(key=c.key, base=base, repeat=j, **trace))
            if (i+1) % 4 == 0:
                print(args.model, j, i+1, len(chosen), flush=True)
    return dict(records=records, gpu=torch.cuda.get_device_name())


def summarize(chosen, traces, reference):
    measurements = []
    renames = {"geometry_s": "earlier_s", "template_s": "support_s"}
    for trace in traces:
        point = trace.copy()
        for key, field in renames.items():
            point[key] = point.pop(field)
        measurements.append(point)
    for summary in timing.summarize(chosen, measurements, reference):
        yield {renames.get(k, k): v for k, v in summary.items()}


def run(args):
    cfg = load_config(args.config)
    files = suite.provenance(args)
    for module in (__file__, timing.__file__, timing.prior.__file__, app.__file__, app.rules.__file__,
                   app.prior.__file__, app.prior.rules.__file__):
        files[str(module)] = digest(module)
    bench = timing.prior.bench
    rows, cases = bench.roster(Path(cfg["bench_root"]), files, "lock")
    chosen = timing.prior.sample(rows, cases, cfg["seed"])
    opts = Namespace(split="lock", device=args.device)
    env = {k: os.environ.get(k) for k in timing.THREADS}
    if set(env.values()) != {"1"}:
        raise ValueError("Use one OMP, OpenBLAS and MKL thread")
    stamp = dict(inputs=files, settings=bench.runtime(opts, cfg, args.model), threads=env)
    if args.plan:
        print(len(chosen), "paragraphs,", len(chosen)*4, "timed requests")
        return
    folder = args.root/"final-audit"
    receipt = read(folder/"mini.inputs.json")
    gt = folder/"lock"/(args.model+".json")
    if receipt["stage"] != "mini" or receipt["inputs"][str(gt)] != digest(gt):
        raise ValueError("Wrong reference")
    source = receipt["inputs"]
    if any(files[p] != source[p] for p in files if p in source) or any(
            str(p) not in source for p in (args.font, args.alternative)):
        raise ValueError("Reference scripts, font or images changed")
    reference = expected(chosen, read(gt))
    path = args.output.with_suffix(".measurements.json")
    if not args.cached:
        if path.exists():
            raise FileExistsError("Use --cached or a new output name")
        save(path, dict(stamp=stamp, **measure(args, cfg, chosen)))
    raw = read(path)
    if raw["stamp"] != stamp:
        raise ValueError("Measurement inputs changed")
    output = [dict(model=args.model, gpu=raw["gpu"], **t)
              for t in summarize(chosen, raw["records"], reference)]
    print(write_table(output, args.output), "timing comparisons")
    save(args.output.with_suffix(".inputs.json"),
         dict(observations=digest(path), output=digest(args.output), reference=digest(gt)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--font", type=Path, required=True)
    parser.add_argument("--alternative", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("runs/evidence"))
    parser.add_argument("--output", type=Path, required=True)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--plan", action="store_true")
    flags.add_argument("--cached", action="store_true")
    run(parser.parse_args())

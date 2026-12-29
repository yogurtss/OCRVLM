#!/usr/bin/env python3
"""Measure live native generation, geometry and full-word checks on the same 24 crops."""

from argparse import ArgumentParser, Namespace
from copy import deepcopy
import os
from pathlib import Path

import torch

import profile_letter_templates as timing
import read_ocr_repair as app
from run_hncd_config import load_config
from ocr_mech.config import digest, read, save
from ocr_mech.report.evidence_tables import MODELS, write_table


def expected(chosen, targets):
    fingerprint = timing.prior.bench.direct.fingerprint
    out = {}
    for _, _, c in chosen:
        record = targets[c.key]
        for base, label in zip(timing.BASES, ("single", "combined"), strict=True):
            item = record[label]
            out[c.key, base] = dict(
                native=fingerprint(record["single"]["source"]),
                source=fingerprint(item["source"]), before=fingerprint(item["shaped"]),
                final=fingerprint(item["pred"]),
            )
    return out


def time_request(reader, path):
    # The earlier timer already separates the return of the first reader and the geometry step.
    trace = timing.observe(reader, path, torch.cuda.synchronize)
    trace["word_s"] = trace.pop("template_s")
    return trace


@torch.inference_mode()
def measure(args, cfg, chosen):
    if not args.device.startswith("cuda"):
        raise ValueError("Live measurement needs a single CUDA device")
    torch.cuda.set_device(args.device)
    torch.manual_seed(cfg["seed"])
    readers = {}
    for base in timing.BASES:
        r = app.RepairReader(deepcopy(cfg), args.model, "paragraph", args.device, args.font,
                             single=base == "original")
        r.reader.reader = timing.Checkpoint(r.reader.reader, torch.cuda.synchronize)
        r.reader = timing.Checkpoint(r.reader, torch.cuda.synchronize)
        readers[base] = r
    for reader in readers.values():
        time_request(reader, chosen[0][2].path)
    records = []
    for j in range(2):
        for i, (_, _, c) in enumerate(chosen):
            sequence = timing.BASES if (i+j) % 2 == 0 else timing.BASES[::-1]
            for base in sequence:
                trace = time_request(readers[base], c.path)
                records.append(dict(key=c.key, base=base, repeat=j, **trace))
            if (i+1) % 4 == 0:
                print(args.model, j, i+1, len(chosen), flush=True)
    return dict(records=records, gpu=torch.cuda.get_device_name())


def summarize(chosen, traces, reference):
    measurements = []
    for trace in traces:
        point = trace.copy()
        point["template_s"] = point.pop("word_s")
        measurements.append(point)
    for summary in timing.summarize(chosen, measurements, reference):
        yield {("word_s" if k == "template_s" else k): v for k, v in summary.items()}


def run(args):
    cfg = load_config(args.config)
    paths = (args.config, args.font, __file__, timing.__file__, timing.prior.__file__, app.__file__,
             app.rules.__file__, app.letters.__file__, app.letters.rules.__file__,
             app.letters.shape.__file__, app.match.__file__, app.match.prior.__file__,
             app.match.glyphs.__file__, app.letters.shape.geometry.__file__)
    files = {str(k): digest(k) for k in paths}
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
    folder = args.root/"repair-lock"
    receipt = read(folder/"inputs.json")
    gt = folder/(args.model+".json")
    if receipt["split"] != "lock" or receipt["inputs"][str(gt)] != digest(gt):
        raise ValueError("Wrong reference")
    source = receipt["inputs"]
    if any(files[p] != source[p] for p in files if p in source) or str(args.font) not in source:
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
    parser.add_argument("--root", type=Path, default=Path("runs/evidence"))
    parser.add_argument("--output", type=Path, required=True)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--plan", action="store_true")
    flags.add_argument("--cached", action="store_true")
    run(parser.parse_args())

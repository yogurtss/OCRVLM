#!/usr/bin/env python3
"""Pair end-to-end single-request timings in rotating order with no prediction cache."""

import argparse
import sys
import time
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import torch
from run_hncd_config import load_config

from ocr_mech.config import digest, save
from ocr_mech.data.server import validate_manifest
from ocr_mech.experiments.benchmark import Decoder
from ocr_mech.experiments.matrix import dependencies, plan


def sample(rows, n, seed):
    """Hash within task without reference to output length, correctness, or edits."""
    rank = lambda r: sha256(f"{seed}/{r['sample_id']}".encode()).digest()
    groups = defaultdict(list)
    for r in sorted(rows, key=rank):
        groups[r["task"]].append(r)
    return sorted([r for items in groups.values() for r in items[:n]], key=rank)


@torch.inference_mode()
def run(cfg, args):
    root = Path(cfg["bench_root"])
    methods = plan(cfg, [args.model], args.methods)[args.model]
    if "baseline" not in methods or args.per_task <= 0:
        raise ValueError("Timing requires a baseline and a positive sample count")
    if any(
        dependencies(d, cfg["methods"][d])
        for m in methods
        for d in dependencies(m, cfg["methods"][m])
    ):
        raise ValueError("Timing supports only direct dependencies")
    rows = sample(validate_manifest(args.manifest, root, []), args.per_task, cfg["seed"])
    if not rows or args.repeats < 1:
        raise ValueError("Empty timing run")
    torch.manual_seed(cfg["seed"])
    gpu = args.device.startswith("cuda")
    if gpu:
        torch.cuda.set_device(args.device)
    decoder = Decoder(cfg, cfg["models"][args.model], args.device)
    info = dict(
        source_sha256=digest(args.manifest),
        seed=cfg["seed"],
        runtime=cfg["runtime"],
        model=cfg["models"][args.model],
        methods={m: cfg["methods"][m] for m in methods},
        device=torch.cuda.get_device_name() if gpu else args.device,
        pytorch=str(torch.__version__),
        repeats=args.repeats,
        per_task=args.per_task,
        measurements=[],
        summary={},
    )

    def execute(r, name):
        image_path = root / r["image"]
        if gpu:
            torch.cuda.synchronize()
        start = time.perf_counter()
        deps = dependencies(name, cfg["methods"][name])
        cache = {d: decoder.predict(image_path, r, d, {}) for d in deps}
        pred = decoder.predict(image_path, r, name, cache)
        base = pred if name == "baseline" else cache.get("baseline")
        if gpu:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        return dict(
            sample_id=r["sample_id"],
            task=r["task"],
            method=name,
            seconds=elapsed,
            base_sha256=sha256(base["pred"].encode()).hexdigest() if base else None,
            output_tokens=pred["n_tokens"],
            pred_sha256=sha256(pred["pred"].encode()).hexdigest(),
        )

    for task in sorted({r["task"] for r in rows}):
        first = next(r for r in rows if r["task"] == task)
        for m in methods:
            execute(first, m)
    for k in range(args.repeats):
        for i, r in enumerate(rows):
            start = (i + k) % len(methods)
            for m in methods[start:] + methods[:start]:
                item = execute(r, m)
                item.update(repeat=k)
                info["measurements"].append(item)
            if (i + 1) % 10 == 0:
                print(k, i + 1, flush=True)
    for r in rows:
        these = [x for x in info["measurements"] if x["sample_id"] == r["sample_id"]]
        identities = {x["base_sha256"] for x in these if x["base_sha256"] is not None}
        if len(identities) != 1:
            raise RuntimeError(f"Unstable baseline on {r['sample_id']}")
        for x in these:
            record = next(
                item
                for item in these
                if item["repeat"] == x["repeat"] and item["method"] == "baseline"
            )
            x["triggers"] = x["pred_sha256"] not in identities
            x["base_sha256"] = record["base_sha256"]
            x["tokens"] = record["output_tokens"]
    for task in sorted({r["task"] for r in rows}):
        info["summary"][task] = {}
        total = sum(
            x["seconds"]
            for x in info["measurements"]
            if x["task"] == task and x["method"] == "baseline"
        )
        for m in methods:
            sel = [x for x in info["measurements"] if x["task"] == task and x["method"] == m]
            x = np.array([r["seconds"] for r in sel])
            rec = dict(
                n=len(x),
                median_ms=float(np.median(x) * 1e3),
                p95_ms=float(np.quantile(x, 0.95) * 1e3),
                ratio=float(x.sum() / total),
                changes=sum(i["triggers"] for i in sel),
            )
            info["summary"][task][m] = rec
            print(task, m, rec)
    save(args.output, info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/server.yaml")
    parser.add_argument(
        "--methods", nargs="+", default=["baseline", "line_evidence", "local_evidence"]
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--model", default="paddle18")
    parser.add_argument("--per-task", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(load_config(args.config), args)

#!/usr/bin/env python3
"""Do borrowed first tokens select the wrong line when both lines start the same way?"""

import argparse
import csv
import gc
from pathlib import Path

from PIL import Image
import torch

from run_hncd_config import load_config
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, read, save
from ocr_mech.data import edge_pairs, prefix_pairs
from ocr_mech.data.single_reader import pixel_hash
from ocr_mech.experiments import requested_line
from ocr_mech.metrics import prefix_collision as metrics
from ocr_mech.tracing import free_routes, prefix_collision, row_identity, stop_routes

LOCK = Path("configs/datasets/prefix_pairs.lock.json")


def roster(args, bench):
    if args.init:
        if LOCK.exists():
            raise FileExistsError(LOCK)
        index = {}
        for name in prefix_pairs.SOURCES:
            groups = prefix_pairs.select(bench, args.root, name, LOCK.parent)
            index[name] = [[r["sample_id"] for r in group] for group in groups]
        save(LOCK, index)
    result = {}
    for name, entries in read(LOCK).items():
        _, suite, protocol, n = prefix_pairs.SOURCES[name]
        manifest = bench / "evidence_lines" / f"{suite}.jsonl"
        bound = read(LOCK.parent / f"{protocol}.lock.json")
        if len(entries) != n or digest(manifest) != bound["manifests"][suite]:
            raise ValueError("Wrong split or sample size")
        rows = {r["sample_id"]: r for r in prefix_pairs.read_rows(manifest)}
        selected = [[rows[k] for k in group] for group in entries]
        if (
            len({r["group_id"] for g in selected for r in g}) != n * 4
            or any(len(g) != 4 for g in selected)
        ):
            raise ValueError("Overlapping pairs")
        result[name] = selected
    if set(result) != set(prefix_pairs.SOURCES):
        raise ValueError("Incomplete split roster")
    return result


def views(strips):
    target, mate, other = strips
    a = requested_line.scenes(mate, target)
    b = requested_line.scenes(other, target)
    return [a[0][0], b[0][0], a[0][2], a[1][2], b[1][2], a[0][1], b[0][1]]


def load_strip(bench, r):
    with Image.open(bench / r["image"]) as im:
        if pixel_hash(im) != r["pixel_sha256"]:
            raise ValueError("Different pixels")
        return edge_pairs.line_strip(im)


def run(args, cfg, bench, selection, model, inputs):
    ctx = None
    spec = cfg["models"][model]
    common = dict(
        driver=digest(__file__), lock=digest(LOCK), seed=cfg["seed"], model=spec,
        device=args.device, runtime=cfg["runtime"],
        code=[digest(m.__file__) for m in (
            edge_pairs, requested_line, free_routes, prefix_collision, row_identity, stop_routes
        )],
    )
    records = []
    for name, groups in selection.items():
        for i, group in enumerate(groups):
            for j in range(4):
                rows = [group[j], group[j ^ 1], group[j ^ 2]]
                key = f"{name}-{i:02d}"
                path = args.output / model / f"{key}-{j}.json"
                sig = dict(common, ids=[r["sample_id"] for r in rows],
                           hashes=[r["pixel_sha256"] for r in rows])
                if not args.cached and not path.exists():
                    if ctx is None:
                        ctx = line_context(spec, cfg["runtime"], args.device)
                        if any(p.requires_grad for p in ctx.model.parameters()):
                            raise ValueError("Non-frozen adapter")
                    value = prefix_collision.generate(ctx, views([load_strip(bench, r) for r in rows]))
                    save(path, dict(protocol=sig, item=value))
                stored = read(path)
                if stored["protocol"] != sig:
                    raise ValueError("Prefix protocol changed")
                inputs[str(path)] = digest(path)
                records.append((key, [r["gt"] for r in rows], stored["item"]))
            print(model, name, i + 1, "of", len(groups), flush=True)
    del ctx
    gc.collect()
    if args.device.startswith("cuda") and not args.cached:
        torch.cuda.empty_cache()
    for split in ("pooled", *selection):
        part = [r for r in records if split == "pooled" or r[0].startswith(split + "-")]
        for row in metrics.summarize(part, model):
            yield dict(split=split, **row)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--models", nargs="+", default=prefix_pairs.MODELS)
    p.add_argument("--root", type=Path, default=Path("runs/evidence"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--init", action="store_true", help="Only create the initial matching roster")
    p.add_argument("--cached", action="store_true")
    args = p.parse_args()
    cfg = load_config(args.config)
    bench = Path(cfg["bench_root"])
    selection = roster(args, bench)
    if args.init:
        return
    torch.manual_seed(cfg["seed"])
    inputs = {"metrics": digest(metrics.__file__)}
    table = [
        r for model in args.models for r in run(args, cfg, bench, selection, model, inputs)
    ]
    out = args.output / "effects.csv"
    with out.open("w", encoding="utf8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    save(out.with_suffix(".inputs.json"), dict(inputs=inputs, output_sha256=digest(out)))


if __name__ == "__main__":
    main()

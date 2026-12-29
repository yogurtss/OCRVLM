#!/usr/bin/env python3
"""Measure EOS effects as a clipped neighbor becomes visible on the same canvas."""

import argparse
import csv
import gc
from pathlib import Path

import torch
from PIL import Image


from run_hncd_config import load_config
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.adapters.ctc import LineCTC
from ocr_mech.config import digest, read, save
from ocr_mech.data.edge_pairs import LEVELS, canvases, choose_pairs
from ocr_mech.data.edge_validation import validation_pairs
from ocr_mech.interventions.edge_replay import edge_replay, shared_band
from ocr_mech.experiments.stop_probe import probe_pair
from ocr_mech.metrics.stop_probe import summarize


ROOT = Path(__file__).resolve().parents[1]


def controls(root, a, b, item, context=None):
    """Replay the second veto on saved reads. Optionally run single-model controls."""
    with Image.open(root / a["image"]) as x, Image.open(root / b["image"]) as y:
        views = canvases(x, y)
    for name, image in zip(LEVELS, views, strict=True):
        trial = item["trials"][name]
        base = trial["pred"]
        allowed = trial["scope"] != base and shared_band(image, base, trial["trace"]["band"])
        trial["guarded"] = trial["scope"] if allowed else base
        if context is None:
            continue
        cached = dict(
            pred=base,
            n_tokens=len(trial["ids"]),
            token_ids=trial["ids"],
            at_limit=trial["truncated"],
        )
        text, _, info = edge_replay(context, image, cached, 160, audit=True, restart_tokens=8)
        trial.update(
            edge_window=text,
            edge_replay=info.get("stop_only", base),
            direct_mask=info.get("direct_mask", base),
            aligned_mask=info.get("aligned_mask", base),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument("--models", nargs="+", default=["paddle18", "paddle16", "ovis"])
    parser.add_argument("--output", type=Path, default=Path("runs/evidence/stops"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--validation", action="store_true")
    parser.add_argument("--single-controls", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cached", action="store_true")
    args = parser.parse_args()
    maximum = 32 if args.validation else 48
    if args.limit is None:
        args.limit = maximum
    if not 1 <= args.limit <= maximum:
        parser.error(f"--limit must be between 1 and {maximum}")
    cfg = load_config(args.config)
    root = Path(cfg["bench_root"])
    if args.validation:
        lock = read(ROOT / "configs/datasets/evidence_lines.lock.json")
        pairs = validation_pairs(root, lock)[: args.limit]
    else:
        pairs = choose_pairs(root)[: args.limit]
    torch.manual_seed(cfg["seed"])
    ctc = None
    result = []
    for model in args.models:
        context = None
        spec = cfg["models"][model]
        provenance = dict(
            model=spec,
            device=args.device,
            runtime=cfg["runtime"],
            seed=cfg["seed"],
            sources=[digest(root / "public_mini" / f"hwdb_{s}.jsonl") for s in ("check", "repeat")],
            protocol={
                name: digest(ROOT / "src/ocr_mech" / name)
                for name in (
                    "data/edge_pairs.py",
                    "experiments/stop_probe.py",
                    "tracing/stop_probe.py",
                    "interventions/line_scope.py",
                    "interventions/scoped_fusion.py",
                )
            },
        )
        if args.validation:
            provenance["sources"] = [lock["manifests"]["hwdb_followup"]]
            provenance["protocol"]["replication"] = digest(
                ROOT / "src/ocr_mech/data/edge_validation.py"
            )
        if args.single_controls or args.validation:
            provenance["single_controls"] = args.single_controls
            provenance["protocol"]["edge_replay"] = digest(
                ROOT / "src/ocr_mech/interventions/edge_replay.py"
            )
        records = []
        for i, (a, b) in enumerate(pairs):
            path = args.output / model / f"{i:03d}.json"
            if path.is_file():
                prior = read(path)
                if prior["provenance"] != provenance:
                    raise ValueError(f"Stale run at {path}")
                item = prior["item"]
                controls(root, a, b, item)
            elif args.cached:
                raise FileNotFoundError(path)
            else:
                if ctc is None:
                    ctc = LineCTC(cfg["optional_methods"]["scope_lines"]["root"], args.device)
                if context is None:
                    context = line_context(spec, cfg["runtime"], args.device)
                    if any(p.requires_grad for p in context.model.parameters()):
                        raise RuntimeError("Expected a frozen reader")
                item = probe_pair(context, root, a, b, ctc)
                controls(root, a, b, item, context if args.single_controls else None)
                save(path, dict(provenance=provenance, item=item))
            records.append(item)
            if i % 4 == 0:
                print(model, i + 1, "of", len(pairs), flush=True)
        result.extend(summarize(records, pairs, model))
        print(
            model,
            "identity max",
            max(r["identity_max"] for r in records),
            "clean EOS argmax",
            sum(r["clean_predicts_stop"] for r in records),
            flush=True,
        )
        del context
        gc.collect()
        torch.cuda.empty_cache()
    with (args.output / f"effects_{len(pairs)}.csv").open("w", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(result[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)


if __name__ == "__main__":
    main()

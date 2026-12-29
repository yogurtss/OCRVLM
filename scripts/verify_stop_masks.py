#!/usr/bin/env python3
"""Re-use the actual unconstrained stopping experiment generations on 32 held pairs."""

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
from ocr_mech.data.edge_pairs import LEVELS, canvases
from ocr_mech.data.edge_validation import validation_pairs
from ocr_mech.interventions import center_strip, isolated_line, field_check
from ocr_mech.metrics.stop_masks import summarize

ROOT = Path(__file__).resolve().parents[1]


@torch.inference_mode()
def read_views(ctx, ctc, views, trials, policy):
    result = {}
    for name, image in zip(LEVELS, views, strict=True):
        trial = trials[name]
        old, ids, cap = trial["pred"], trial["ids"], trial["truncated"]
        source = dict(pred=old, n_tokens=len(ids), token_ids=ids, at_limit=cap)
        center, _, info = center_strip.center_read(ctx, image, source, 160, audit=True)
        masked = trial["direct_mask"]  # Already checked for a truncated or invalid proposal.
        short = masked if not cap and isolated_line.shorter(old, masked) else old
        single = center if cap or center != old else short
        both = single
        if single == old and not cap:
            both, _, _ = isolated_line.checked(
                ctx, ctc, image, source, 160, policy["primary"], policy["width_margin"]
            )
        result[name] = dict(
            baseline=old,
            edge_window=trial["edge_window"],
            direct_mask=masked,
            horizontal=info.get("horizontal", old),
            isolated_line=short,
            center_read=center,
            center_isolated=single,
            center_both=both,
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--models", nargs="+", default=["paddle18", "paddle16", "ovis"])
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--cached", action="store_true")
    args = p.parse_args()
    cfg = load_config(args.config)
    root = Path(cfg["bench_root"])
    torch.manual_seed(cfg["seed"])
    lock = read(ROOT / "configs/datasets/evidence_lines.lock.json")
    pairs = validation_pairs(root, lock)
    policy = cfg["optional_methods"]["center_both"]
    provenance = dict(
        device=args.device,
        runtime=cfg["runtime"],
        seed=cfg["seed"],
        policy=policy,
        implementation=[digest(m.__file__) for m in (center_strip, isolated_line, field_check)],
        driver=digest(__file__),
    )
    table = []
    ctc = None
    for name in args.models:
        ctx = None
        records = []
        for i, (a, b) in enumerate(pairs):
            filename = f"{i:03d}.json"
            source = args.source / name / filename
            dest = args.output / name / filename
            model = cfg["models"][name]
            spec = dict(provenance, model=model, source=digest(source))
            original = read(source)
            first = original["provenance"]
            item = original["item"]
            if (
                first["sources"] != [lock["manifests"]["hwdb_followup"]]
                or not first["single_controls"]
            ):
                raise ValueError("Require the original validation run with complete audit trials")
            if any(first[k] != spec[k] for k in ("model", "seed", "runtime", "device")):
                raise ValueError("Inconsistent configuration")
            if (item["target"], item["donor"]) != (a["sample_id"], b["sample_id"]):
                raise ValueError("Original pair changed")
            if dest.exists():
                cached = read(dest)
                if cached["provenance"] != spec:
                    raise ValueError(f"Stale mask audit at {dest}")
                row = cached["item"]
            elif args.cached:
                raise FileNotFoundError(dest)
            else:
                if ctx is None:
                    ctx = line_context(model, cfg["runtime"], args.device)
                    if any(p.requires_grad for p in ctx.model.parameters()):
                        raise RuntimeError("Expected frozen models")
                if ctc is None:
                    ctc = LineCTC(policy["primary"]["root"], args.device)
                with Image.open(root / a["image"]) as x, Image.open(root / b["image"]) as y:
                    views = canvases(x, y)
                reads = read_views(ctx, ctc, views, item["trials"], policy)
                row = dict(target=item["target"], donor=item["donor"], reads=reads)
                save(dest, dict(provenance=spec, item=row))
            records.append(row)
            if i % 4 == 0:
                print(name, i + 1, "of", len(pairs), flush=True)
        table.extend(summarize(records, pairs, name))
        del ctx
        gc.collect()
        if not args.cached and args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    with (args.output / "effects_32.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)


if __name__ == "__main__":
    main()

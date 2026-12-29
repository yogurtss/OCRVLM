#!/usr/bin/env python3
"""Resolve convolution vs recurrent storage on the previously frozen real-crop comparisons."""

import argparse
import csv
from dataclasses import asdict
from pathlib import Path

import torch
from PIL import Image

from run_hncd_config import load_config
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, read, save
from ocr_mech.data import natural_edges as data
from ocr_mech.metrics.hybrid_state import collapsed, summarize
from ocr_mech.tracing import hybrid_state, natural_edges, stop_probe, stop_routes

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--suites", choices=list(data.SPLITS), nargs="+", default=list(data.SPLITS))
    p.add_argument("--alignment", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--cached", action="store_true")
    args = p.parse_args()
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    root = Path(cfg["bench_root"])
    model = cfg["models"]["ovis"]
    ctx = None
    table, inputs = [], {}
    for suite in args.suites:
        _, images = data.eligible(suite, root, args.alignment, ROOT / "configs/datasets")
        records = []
        for i, (row, band, registration) in enumerate(images):
            sample = row["sample_id"]
            origin = args.reference / "ovis" / (sample + ".json")
            ref = read(origin)
            spec = dict(
                model=model,
                suite=suite,
                mask=asdict(band),
                sample=sample,
                device=args.device,
                pixels=row["pixel_sha256"],
                registration=registration,
                seed=cfg["seed"],
                runtime=cfg["runtime"],
                protocol=[
                    digest(m.__file__) for m in (data, natural_edges, stop_probe, stop_routes)
                ],
                geometry=digest(ROOT / "src/ocr_mech/interventions/center_strip.py"),
            )
            if ref["provenance"] != spec or ref["record"]["group"] != row["group_id"]:
                raise ValueError("Different natural-edge protocol")
            inputs[str(origin)] = digest(origin)
            protocol = dict(
                original=digest(origin),
                module=digest(hybrid_state.__file__),
                driver=digest(__file__),
            )
            path = args.output / "ovis" / origin.name
            if path.exists():
                cached = read(path)
                if cached["protocol"] != protocol:
                    raise ValueError("Hybrid cache protocol changed")
                result = cached["result"]
            elif args.cached:
                raise FileNotFoundError(path)
            else:
                if ctx is None:
                    ctx = line_context(model, cfg["runtime"], args.device)
                    if any(p.requires_grad for p in ctx.model.parameters()):
                        raise ValueError("Frozen models only")
                with Image.open(root / row["image"]) as im:
                    result = hybrid_state.measure(ctx, data.conditions(im, band), row["gt"])
                save(path, dict(protocol=protocol, result=result))
            for location in ("start", "end"):
                before = ref["record"][location]["log_odds"]
                now = collapsed(result[location]["odds"])
                result[location]["previous"] = max(
                    abs(x - y) for x, y in zip(before, now, strict=True)
                )
            records.append(dict(sample=sample, group=row["group_id"], out=result))
            inputs[str(path)] = digest(path)
            if not i % 5:
                print(suite, i + 1, "of", len(images), flush=True)
        table.extend(summarize(records, suite))
    out = args.output / "effects.csv"
    with out.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    save(out.with_suffix(".inputs.json"), inputs)
    print(len(table), "grouped comparisons")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Check residual disagreements on a fixed, externally produced line transcription."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

from PIL import Image
import torch

from run_hncd_config import load_config
from score_dataset_metrics import matrix_data
from score_evidence import DEFAULT_MODELS, load_lines
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.adapters.ctc import LineCTC, REVISION
from ocr_mech.config import digest, read, save
from ocr_mech.data.single_reader import pixel_hash
from ocr_mech.interventions import han_evidence, line_evidence, word_check, word_views
from ocr_mech.metrics.line_arbitration import arbitrate

SETS = {
    "development": (
        "center",
        ("vis_check", "vis_probe", "vis_shift", "vis_sibling", "hwdb_check", "hwdb_repeat"),
    ),
    "followup": (
        "center",
        ("vis_extent", "vis_cover", "vis_followup", "hwdb_extent", "hwdb_followup"),
    ),
    "transfer": ("transfer", ("vis_transfer", "hwdb_test8", "hwdb_passage")),
    "recheck": ("recheck", ("vis_recheck", "hwdb_recheck")),
    "older": ("history", ("vis_dev", "vis_reserve")),
}


def records(cfg, root, group, model, inputs):
    folder, suites = SETS[group]
    bench = Path(cfg["bench_root"])
    matrix = root / folder
    for suite in suites:
        run = read(matrix / suite / model / "run.json")
        if run["model"] != cfg["models"][model] or run["runtime"] != cfg["runtime"]:
            raise ValueError("Different reference system")
        rows, methods = matrix_data(matrix, model, [suite], bench, inputs)
        systems = load_lines(matrix, [suite], model, methods, inputs, require_ctc=True)
        for r in rows:
            if not r.get("pixel_sha256"):
                with Image.open(bench / r["image"]) as im:
                    r["pixel_sha256"] = pixel_hash(im)
        both = arbitrate(bench, rows, systems, methods)["clipped_both"]
        yield suite, rows, both, systems["ctc_only"]


def trials(cfg, args, name, inputs):
    info = dict(
        device=args.device,
        model=cfg["models"][name],
        runtime=cfg["runtime"],
        seed=cfg["seed"],
        ctc=REVISION,
        driver=digest(__file__),
        implementation=[
            digest(m.__file__) for m in (han_evidence, word_check, word_views, line_evidence)
        ],
    )
    ctx = ctc = None
    for group in args.groups:
        for suite, rows, current, controls in records(cfg, args.root, group, name, inputs):
            n = 0
            for row in rows:
                key = row["sample_id"]
                base, other = current[key]["pred"], controls[key]["pred"]
                if not han_evidence.disputes(base, other):
                    continue
                path = args.output / suite / name / (key + ".json")
                spec = dict(info, id=key, image=row["pixel_sha256"], base=base, ctc_text=other)
                if not args.cached and not path.exists():
                    if ctx is None:
                        ctx = line_context(info["model"], cfg["runtime"], args.device)
                        ctc = LineCTC(
                            cfg["optional_methods"]["evidence_lines"]["root"], args.device
                        )
                        if any(
                            p.requires_grad for obj in (ctx, ctc) for p in obj.model.parameters()
                        ):
                            raise ValueError("Only frozen models can run this test")
                    with Image.open(Path(cfg["bench_root"]) / row["image"]) as image:
                        if pixel_hash(image) != spec["image"]:
                            raise ValueError(f"Image changed for {key}")
                        sample = han_evidence.probe(ctx, ctc, image.convert("RGB"), base, other)
                        save(path, dict(protocol=spec, item=sample))
                item = read(path)
                if item["protocol"] != spec:
                    raise ValueError(f"Stale dispute record {path}")
                inputs[str(path)] = digest(path)
                n += 1
                if not args.cached and n % 20 == 1:
                    print(name, suite, n, flush=True)
            print(name, suite, n, "of", len(rows), "eligible", flush=True)
    del ctx, ctc
    gc.collect()
    if args.device.startswith("cuda") and not args.cached:
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--groups", choices=SETS, nargs="+", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--root", type=Path, default=Path("runs/evidence"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cached", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    inputs = {}
    for model in args.models:
        trials(cfg, args, model, inputs)
    save(args.output / "inputs.json", inputs)

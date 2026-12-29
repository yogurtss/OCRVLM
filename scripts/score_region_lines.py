#!/usr/bin/env python3
"""Run a supported native region interface on each line and compare on paired predictions."""

from __future__ import annotations

import argparse
import csv
import gc
from collections import Counter
from hashlib import sha256
from pathlib import Path

import torch
from PIL import Image

from run_hncd_config import load_config
from score_dataset_metrics import matrix_data
from score_evidence import DEFAULT_MODELS, load_lines

from ocr_mech.adapters import region_ocr
from ocr_mech.adapters.benchmark import BenchmarkModel
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, read, save
from ocr_mech.interventions.center_strip import shortening_or_retry
from ocr_mech.interventions.isolated_line import shorter
from ocr_mech.metrics.dataset_scores import matrix_pair
from ocr_mech.metrics.evidence import measure


def controlled(base, center, window, query):
    """Replace only the re-read operation, keeping both earlier gates unchanged."""
    old, capped = base["pred"], base["at_limit"]
    if query:
        if center.get("band") and shortening_or_retry(old, query, capped):
            return query
        if not capped and window.get("band") and shorter(old, query):
            return query
    return old


def line_digests(matrix, suite, rows, inputs):
    """Older VisCGEC manifests lack pixel hashes. Rejoin the verified historical image panel."""
    if all(r.get("pixel_sha256") for r in rows):
        return [r["pixel_sha256"] for r in rows]
    if suite not in {"vis_dev", "vis_check"} or any("pixel_sha256" in r for r in rows):
        raise ValueError("Missing or inconsistent line pixel hashes")
    path = matrix.parent / "cross-grid/plan.json"
    receipt = path.with_name("inputs.json")
    inputs.update({str(p): digest(p) for p in (path, receipt)})
    if inputs[str(path)] != read(receipt)["inputs"][str(path)]:
        raise ValueError("Historical pixel plan changed")
    plan = read(path)
    if plan["manifests"][suite] != digest(matrix / suite / "manifest.jsonl"):
        raise ValueError("Historical line manifest changed")
    cases = [r for r in plan["cases"] if r["suite"] == suite]
    if len(cases) != len(rows) or len({c["key"] for c in cases}) != len(rows):
        raise ValueError("Missing or repeated line")
    for i, (row, case) in enumerate(zip(rows, cases, strict=True)):
        if (i, row["sample_id"], row["image"]) != (case["index"], case["key"], case["path"]):
            raise ValueError("Historical line identity mismatch")
    return [c["pixels"] for c in cases]


def infer(args, cfg, model, suite, adapter, ctx, inputs):
    root = Path(cfg["bench_root"])
    rows, raw = matrix_data(args.matrix, model, [suite], root, inputs)
    methods = load_lines(args.matrix, [suite], model, raw, inputs)
    if len({r["source"] for r in rows}) != 1 or any(r["task"] != "text" for r in rows):
        raise ValueError("A single text dataset is required")
    run = read(args.matrix / suite / model / "run.json")
    if (run["model"], run["runtime"], run["seed"]) != (
        cfg["models"][model],
        cfg["runtime"],
        cfg["seed"],
    ):
        raise ValueError("Model or runtime changed")
    prompt = region_ocr.template_for(run["model"])
    limit = cfg["runtime"]["max_new_tokens"]["text"]
    protocol = dict(
        code=digest(region_ocr.__file__),
        prompt=prompt,
        device=args.device,
        **{k: run[k] for k in ("manifest_sha256", "seed", "model", "runtime", "local_weights")},
    )
    systems = {
        key: methods[key]
        for key in (
            "baseline",
            "center_prompt",
            "horizontal_length",
            "center_isolated",
            "center_both",
        )
        if key in methods
    }
    modes = ["pred"] if run["model"]["arch"] == "ovis" else ["pred", "nearest"]
    failures = Counter()
    attempted = 0
    hashes = line_digests(args.matrix, suite, rows, inputs)
    for i, r in enumerate(rows):
        k = r["sample_id"]
        path = args.output / suite / model / f"{i:05d}.json"
        with Image.open(root / r["image"]) as f:
            image = f.convert("RGB")
        if sha256(image.tobytes()).hexdigest() != hashes[i]:
            raise ValueError("Changed image")
        if path.is_file():
            data = read(path)
            if data["protocol"] != protocol or data["sample_id"] != k:
                raise ValueError("Stale region results")
            answer = data["region"]
        elif args.cached:
            raise FileNotFoundError(path)
        else:
            answer = region_ocr.recognize(adapter, ctx, [image], prompt, ("center",), limit)[0][
                "center"
            ]
            save(path, dict(protocol=protocol, sample_id=k, region=answer))
        inputs[str(path)] = digest(path)
        base = raw["baseline"][k]
        center, window = raw["center_audit"][k], raw["window_audit"][k]
        triggered = bool(center.get("band") or window.get("band"))
        attempted += triggered
        for mode in modes:
            text = answer[mode]
            name = "region" if mode == "pred" else mode
            systems.setdefault(name, {})[k] = {"pred": text or base["pred"]}
            systems.setdefault(name + "_gate", {})[k] = {
                "pred": controlled(base, center, window, text)
            }
            for suffix in ("", "_gate"):
                if suffix and not triggered:
                    continue
                if not text:
                    cause = "truncated" if answer["truncated"] else "unusable"
                    failures[name + suffix, cause] += 1
        if i % 50 == 0:
            print(model, suite, i + 1, "of", len(rows), flush=True)
    comparisons = [("baseline", method, method != "baseline") for method in systems]
    comparisons.extend(
        (other, "center_isolated", True)
        for other in systems
        if other.startswith(("region", "nearest"))
    )
    for data in measure(rows, systems, matrix_pair, comparisons):
        name = data["method"]
        count = attempted if name.endswith("_gate") else len(rows)
        total = count if name.startswith(("region", "nearest")) else 0
        yield dict(
            model=model,
            suite=suite,
            region_calls=total,
            unusable=failures[name, "unusable"],
            truncated=failures[name, "truncated"],
            **data,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--matrix", type=Path, required=True)
    p.add_argument("--suites", nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--cached", action="store_true")
    args = p.parse_args()
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    inputs, records = {}, []
    for model in args.models:
        spec = cfg["models"][model]
        adapter = ctx = None
        if not args.cached:
            adapter = BenchmarkModel(spec, cfg["runtime"], args.device)
            if any(t.requires_grad for t in adapter.model.parameters()):
                raise ValueError("Frozen weights required")
            ctx = line_context(spec, cfg["runtime"], args.device, adapter=adapter)
        for suite in args.suites:
            records.extend(infer(args, cfg, model, suite, adapter, ctx, inputs))
        del ctx, adapter
        gc.collect()
        if not args.cached and args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    output = args.output / "region_lines.csv"
    with output.open("w", newline="", encoding="utf8") as f:
        keys = dict.fromkeys(k for r in records for k in r)
        writer = csv.DictWriter(f, fieldnames=list(keys), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    save(output.with_suffix(".inputs.json"), dict(inputs=inputs, output_sha256=digest(output)))


if __name__ == "__main__":
    main()

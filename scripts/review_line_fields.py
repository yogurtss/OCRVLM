#!/usr/bin/env python3
"""Review cached line decisions. Loads only the native tokenizer and auxiliary reader."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

from PIL import Image

from run_hncd_config import load_config
from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.interventions.field_check import check_fields


def input_hashes(folder, method):
    run = read(folder / "run.json")
    manifest = folder.parent / "manifest.jsonl"
    if run["manifest_sha256"] != digest(manifest):
        raise ValueError("Manifest changed")
    return dict(
        manifest=run["manifest_sha256"],
        model=run["model"],
        runtime=run["runtime"],
        policy=run["methods"][method],
        baseline=digest(folder / "baseline.jsonl"),
        predictions=digest(folder / (method + ".jsonl")),
        check=digest(Path(__file__).parents[1] / "src/ocr_mech/interventions/field_check.py"),
        width_margin=math.log(1024),
    )


def field_path(folder, method, backend):
    if backend not in {"cpu", "cuda"}:
        raise ValueError(f"Unknown field backend {backend}")
    suffix = ".fields.cuda.json" if backend == "cuda" else ".fields.json"
    return folder / (method + suffix)


def load_reviews(folders, method, inputs):
    """Keep CPU traces immutable and do not mix backends across suites in a comparison."""
    choice = os.environ.get("OCR_FIELD_BACKEND", "auto")
    if choice == "auto":
        gpu = [field_path(f, method, "cuda").is_file() for f in folders]
        if any(gpu) and not all(gpu):
            raise ValueError("Incomplete CUDA field review. Complete all suites or select CPU.")
        choice = "cuda" if any(gpu) else "cpu"
    records = [load_review(f, method, inputs, choice) for f in folders]
    if choice == "cuda" and any(r is None for r in records):
        raise ValueError("Missing requested CUDA field review")
    return records


def load_review(folder, method, inputs, backend="cpu"):
    path = field_path(folder, method, backend)
    if not path.is_file():
        return None
    record = read(path)
    if record.get("device", "cpu").split(":")[0] != backend:
        raise ValueError(f"Unexpected field verification device {path}")
    if record["inputs"] != input_hashes(folder, method):
        raise ValueError(f"Stale field review {path}")
    if len(record["rows"]) != len({r["sample_id"] for r in record["rows"]}):
        raise ValueError(f"Repeated field review {path}")
    inputs[str(path)] = digest(path)
    return {r["sample_id"]: r for r in record["rows"]}


def review(folder, method, root, reader, tok, model):
    spec = input_hashes(folder, method)
    if spec["model"] != model:
        raise ValueError("Use the same local checkpoint")
    limit = spec["runtime"]["max_new_tokens"]["text"]
    samples = read_rows(folder.parent / "manifest.jsonl")
    base, parent = [
        {x["sample_id"]: x for x in read_rows(folder / (key + ".jsonl"))}
        for key in ("baseline", method)
    ]
    if not (base.keys() == parent.keys() == {r["sample_id"] for r in samples}):
        raise ValueError("Incomplete predictions")
    results = []
    for row in samples:
        k = row["sample_id"]
        if row["task"] != "text":
            raise ValueError("Expect a text suite")
        initial, reference = base[k], parent[k]
        if initial["at_limit"]:
            text, log = initial["pred"], dict(reason="limit")
        else:
            with Image.open(root / row["image"]) as image:
                text, log = check_fields(
                    reader,
                    image,
                    initial["pred"],
                    reference,
                    margin=spec["policy"]["spans"]["margin"],
                    width_margin=spec["width_margin"],
                )
        if text != reference["pred"]:
            ids = tok.encode(text, add_special_tokens=False)
            if not ids or len(ids) >= limit or tok.decode(ids, skip_special_tokens=True) != text:
                text, log = reference["pred"], dict(reason="encoding")
        results.append(dict(sample_id=k, pred=text, **log))
    dest = field_path(folder, method, reader.device.split(":")[0])
    result = dict(inputs=spec, rows=results)
    if reader.device != "cpu":
        result["device"] = reader.device
    if dest.exists():
        if read(dest) != result:
            raise ValueError(f"Field results changed at {dest}. Use a separate matrix.")
    else:
        save(dest, result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--matrix", type=Path, required=True)
    p.add_argument("--device", default="cpu", help="Store CPU or CUDA field scores separately")
    p.add_argument("--suites", nargs="+", required=True)
    p.add_argument("--models", nargs="+", default=["paddle18", "paddle16", "ovis"])
    p.add_argument("--parent", choices=["scope_lines", "evidence_lines"], default="evidence_lines")
    args = p.parse_args()
    from transformers import AutoTokenizer

    from ocr_mech.adapters.ctc import LineCTC

    cfg = load_config(args.config)
    import torch

    if torch.device(args.device).type not in {"cpu", "cuda"}:
        p.error("Expected cpu or cuda[:index]")
    if args.device.startswith("cpu") and args.device != "cpu":
        p.error("Use cpu without a device index")
    reader = LineCTC(cfg["optional_methods"][args.parent]["root"], args.device)
    for model in args.models:
        spec = cfg["models"][model]
        tok = AutoTokenizer.from_pretrained(spec["path"], local_files_only=True)
        for suite in args.suites:
            folder = args.matrix / suite / model
            review(folder, args.parent, Path(cfg["bench_root"]), reader, tok, spec)
            print(suite, model, flush=True)


if __name__ == "__main__":
    main()

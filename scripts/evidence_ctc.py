#!/usr/bin/env python3
"""Run the frozen auxiliary reader alone on every handwriting line, with no routing."""

import argparse
from hashlib import sha256
from pathlib import Path

from PIL import Image

from run_hncd_config import load_config
from ocr_mech.adapters.ctc import FILES, REVISION, LineCTC
from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows, write_rows


def identity(manifest):
    return dict(manifest_sha256=digest(manifest), revision=REVISION, files=FILES)


def load_control(folder, inputs):
    file = folder / "ctc_only.jsonl"
    metadata = file.with_suffix(".json")
    if not file.exists():
        return None
    info = read(metadata)
    if info["inputs"] != identity(folder / "manifest.jsonl") or info["output"] != digest(file):
        raise ValueError(f"Stale auxiliary read at {file}")
    inputs[str(file)] = info["output"]
    inputs[str(metadata)] = digest(metadata)
    return {row["sample_id"]: row for row in read_rows(file)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/server.yaml", type=Path)
    p.add_argument("--matrix", required=True, type=Path)
    p.add_argument("--suites", nargs="+", required=True)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    cfg = load_config(args.config)
    reader = None
    for suite in args.suites:
        folder = args.matrix / suite
        manifest = folder / "manifest.jsonl"
        rows = read_rows(manifest)
        cached = load_control(folder, {})
        if cached is not None:
            if {r["sample_id"] for r in rows} != cached.keys():
                raise ValueError("Incomplete CTC control")
            continue
        result = []
        if reader is None:
            reader = LineCTC(cfg["optional_methods"]["evidence_lines"]["root"], args.device)
        for r in rows:
            if r["source"] not in {"viscgec", "casia_hwdb2"} or r["task"] != "text":
                raise ValueError("Expected a handwriting suite")
            with Image.open(Path(cfg["bench_root"]) / r["image"]) as f:
                im = f.convert("RGB")
            if "pixel_sha256" in r and sha256(im.tobytes()).hexdigest() != r["pixel_sha256"]:
                raise ValueError(f"Image changed for {r['sample_id']}")
            result.append(dict(sample_id=r["sample_id"], pred=reader.read(im)[0]))
        file = folder / "ctc_only.jsonl"
        write_rows(file, result)
        save(
            file.with_suffix(".json"),
            dict(inputs=identity(manifest), output=digest(file), device=args.device),
        )
        print(suite, len(result), flush=True)


if __name__ == "__main__":
    main()

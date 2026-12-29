#!/usr/bin/env python3
"""Apply an explicit OCR intervention to image crops without a dataset or labels."""

import argparse
import json
from pathlib import Path

import torch

from run_hncd_config import load_config
from ocr_mech.experiments.frozen_inference import METHODS, FrozenReader


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/server.yaml")
    parser.add_argument("--model", choices=["paddle18", "paddle16", "ovis"], required=True)
    parser.add_argument("--scope", choices=METHODS, required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("images", type=Path, nargs="+")
    args = parser.parse_args()
    if args.method not in METHODS[args.scope]:
        parser.error(f"Choose a {args.scope} method from {', '.join(METHODS[args.scope])}")
    for path in args.images:
        if not path.is_file():
            parser.error(f"Missing image {path}")
    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    reader = FrozenReader(cfg, args.model, args.scope, args.method, args.device)
    for i, path in enumerate(args.images):
        print(json.dumps(dict(index=i, **reader.read(path)), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Read a screen capture with one frozen OCR generation, adjusting periodic interference first."""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path

from PIL import Image
import torch

from read_paragraph_gaps import GapReader
from run_hncd_config import load_config
from ocr_mech.metrics import periodic_noise as rules
from ocr_mech.report.evidence_tables import MODELS


class Reader(GapReader):
    @torch.inference_mode()
    def read(self, path, mode=rules.MAIN, *, controls=False):
        if mode not in rules.MODES:
            raise ValueError("Unknown filter")
        with Image.open(path) as f:
            rgb = f.convert("RGB")
        images, info = rules.render(rgb, rules.MODES if controls else (mode,))
        if not images:
            images = {"raw": rgb}
        reads = {}
        for name, image in images.items():
            batch = self.decoder.adapter.prepare(image, dict(task="text", sample_id="crop", source="unknown",
                                                            quadrant="unknown"))
            text, size, _ = self.decoder.decode(batch, "text", self.limit, "baseline")
            grid = batch["image_grid_thw"][0].tolist()
            reads[name] = dict(pred=text, tokens=size, capped=size >= self.limit, grid=grid,
                               sha256=hashlib.sha256(image.tobytes()).hexdigest())
        if len({tuple(v["grid"]) for v in reads.values()}) != 1:
            raise ValueError("Different native image grids")
        selected = mode if info["active"] else "raw"
        return dict(pred=reads[selected]["pred"], requested=mode, selected=selected, info=info,
                    reads=reads, forwards=len(reads))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--model", choices=MODELS, required=True)
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--mode", choices=rules.MODES, default=rules.MAIN)
    cli.add_argument("images", type=Path, nargs="+")
    args = cli.parse_args()
    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    config = load_config(args.config)
    torch.manual_seed(config["seed"])
    reader = Reader(config, args.model, args.device)
    for j, p in enumerate(args.images):
        print(json.dumps(dict(index=j, **reader.read(p, args.mode)), ensure_ascii=False), flush=True)

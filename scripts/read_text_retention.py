#!/usr/bin/env python3
"""Verify that a joint paragraph review preserves text at both ends of the crop."""

from argparse import ArgumentParser
import json
from pathlib import Path

from PIL import Image
import torch

import read_print_support as prior
from run_hncd_config import load_config
from ocr_mech.interventions import printed_words
from ocr_mech.metrics import text_retention as rules
from ocr_mech.report.evidence_tables import MODELS


def read_lines(aux, image):
    calls = 0

    def observe(module, inputs, output):
        nonlocal calls
        calls += 1

    hook = aux.model.register_forward_hook(observe)
    try:
        lines = [aux.read(p)[0] for _, _, p in printed_words.panels(image)]
    finally:
        hook.remove()
    if len(lines) != calls:
        raise ValueError("Expected one PP6 forward per strip")
    return lines


class RetainedReader:
    def __init__(self, cfg, model, device, font, alternative):
        self.reader = prior.SupportReader(cfg, model, "paragraph", device, font, alternative)
        core = self.reader
        while not hasattr(core, "decoder"):
            core = core.reader
        self.aux = core.decoder.line_ctc

    def read(self, path):
        result = self.reader.read(path)
        a, b = result["original"], result["pred"]
        lines = []
        if rules.needs_lines(a, b):
            with Image.open(path) as image:
                lines = read_lines(self.aux, image.convert("RGB"))
        choice = rules.choose(a, b, lines)
        return dict(result, requested=rules.MAIN, method=rules.MAIN, support_text=b,
                    retention=choice, pp6_forwards=result["pp6_forwards"]+choice["extra"],
                    pred=choice["pred"])


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--model", choices=MODELS, required=True)
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--font", type=Path, required=True)
    cli.add_argument("--alternative", type=Path, required=True)
    cli.add_argument("images", type=Path, nargs="+")
    args = cli.parse_args()
    if not all(p.is_file() for p in [args.font, args.alternative, *args.images]):
        cli.error("Supply both local fonts and valid images")
    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    app = RetainedReader(cfg, args.model, args.device, args.font, args.alternative)
    for i, path in enumerate(args.images):
        print(json.dumps(dict(index=i, **app.read(path)), ensure_ascii=False), flush=True)

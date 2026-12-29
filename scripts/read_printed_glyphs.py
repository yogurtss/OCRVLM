#!/usr/bin/env python3
"""Use agreed neighbors to check one Chinese character in an already transcribed paragraph."""

from argparse import ArgumentParser
import json
from pathlib import Path

from PIL import Image
import torch

from read_checked import CheckedReader
from run_hncd_config import load_config
from ocr_mech.interventions import printed_words
from ocr_mech.metrics import printed_glyphs as glyph
from ocr_mech.report.evidence_tables import MODELS


PRIMARY = "guarded"


class GlyphReader(CheckedReader):
    def __init__(self, cfg, model, device, fonts):
        super().__init__(cfg, model, "paragraph", device)
        self.bank = [glyph.Typeface(path) for path in fonts]

    @torch.inference_mode()
    def read(self, path):
        output = super().read(path)
        text = output["pred"]
        lines = []
        with Image.open(path) as source:
            image = source.convert("RGB")
        if any(map(glyph.han, text)):
            for box, _, panel in printed_words.panels(image):
                other, _ = self.decoder.line_ctc.read(panel)
                lines.append(dict(rect=list(box), text=other))
        edits = glyph.examine(image, text, lines, self.bank)
        result = glyph.apply(text, edits, PRIMARY, self.decoder.adapter.tok, self.limit)
        return dict(output, requested="printed_glyphs", method="printed_glyphs", before_glyphs=text,
                    pred=result["pred"], glyph_check=result, glyphs=edits, extra_lines=len(lines),
                    pp6_forwards=output["pp6_forwards"]+len(lines))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--model", choices=MODELS, required=True)
    cli.add_argument("--font", type=Path, action="append", required=True)
    cli.add_argument("images", nargs="+", type=Path)
    args = cli.parse_args()
    cfg = load_config(args.config)
    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    torch.manual_seed(cfg["seed"])
    reader = GlyphReader(cfg, args.model, args.device, args.font)
    for i, path in enumerate(args.images):
        print(json.dumps(dict(index=i, **reader.read(path)), ensure_ascii=False), flush=True)

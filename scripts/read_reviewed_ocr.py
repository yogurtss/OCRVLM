#!/usr/bin/env python3
"""Apply the exploratory crop-specific review. Report native and reformatted outputs side by side."""

from argparse import ArgumentParser
import json
from pathlib import Path

import torch

from read_checked import CheckedReader
from read_table_markers import MarkerReader
from read_text_retention import RetainedReader
from run_hncd_config import load_config
from ocr_mech.metrics import ocr_notation as notation
from ocr_mech.report.evidence_tables import MODELS


KINDS = ("line", "paragraph", "formula", "table")
VARIANTS = ("native", "native_format", "review", "review_format", "retain")


def present(kind, raw, review):
    """Return all formatting controls. The known crop type determines which renderer is valid."""
    if kind not in KINDS:
        raise ValueError("Select a supported crop type")
    if kind in ("line", "table"):
        return dict(native=raw, native_format=raw, review=review, review_format=review, retain=review)
    options = notation.variants("text" if kind == "paragraph" else kind, raw, review)
    options.setdefault("retain", options["review_format"])
    return options


class Review:
    def __init__(self, cfg, model, scope, device, font=None, alternative=None):
        self.scope = scope
        if scope == "table":
            self.reader = MarkerReader(cfg, model, device)
        elif scope == "paragraph":
            if not font or not alternative:
                raise ValueError("Paragraph review requires two local font files")
            self.reader = RetainedReader(cfg, model, device, font, alternative)
        elif scope in ("line", "formula"):
            self.reader = CheckedReader(cfg, model, scope, device)
        else:
            raise ValueError("Unknown crop type")

    def read(self, path):
        item = self.reader.read(path)
        choices = present(self.scope, item["original"], item["pred"])
        return dict(scope=self.scope, variants=choices, pp6_forwards=item["pp6_forwards"],
                    method=item["method"], pred=choices["review"])


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--model", choices=MODELS, required=True)
    cli.add_argument("--scope", choices=KINDS, required=True)
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--font", type=Path)
    cli.add_argument("--alternative", type=Path)
    cli.add_argument("--output", choices=VARIANTS, default="review")
    cli.add_argument("images", type=Path, nargs="+")
    opts = cli.parse_args()
    cfg = load_config(opts.config)
    torch.manual_seed(cfg["seed"])
    if opts.device.startswith("cuda"):
        torch.cuda.set_device(opts.device)
    app = Review(cfg, opts.model, opts.scope, opts.device, opts.font, opts.alternative)
    for i, path in enumerate(opts.images):
        result = app.read(path)
        result.update(index=i, model=opts.model, selected=opts.output, pred=result["variants"][opts.output])
        print(json.dumps(result, ensure_ascii=False), flush=True)

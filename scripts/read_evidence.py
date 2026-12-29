#!/usr/bin/env python3
"""Read one or more crops with the same scope-specific checks on all three frozen models."""

from argparse import ArgumentParser
import json
from pathlib import Path

import torch

from run_hncd_config import load_config
from ocr_mech.experiments.frozen_inference import FrozenReader
from ocr_mech.interventions import revised_review
from ocr_mech.report.evidence_tables import MODELS


ROOT = Path(__file__).resolve().parents[1]
METHODS = dict(revised_review.METHODS, paragraph="spaced_check")


class EvidenceReader(FrozenReader):
    """Retain the revision's frozen decoder, optional PP6 counter and per-image cleanup."""

    def __init__(self, cfg, model, scope, device="cuda:0"):
        super().__init__(cfg, model, scope, "revised", device)

    def _region(self, path):
        if self.scope != "paragraph":
            return super()._region(path)
        from probe_spaced_blocks import transcribe_block

        result = transcribe_block(self, path)
        texts = result["texts"]
        return dict(
            pred=texts[METHODS["paragraph"]], original=texts["baseline"],
            revised=texts["block_check"], trace=result["counts"],
        )

    def read(self, path):
        result = super().read(path)
        return dict(result, requested="evidence", method=METHODS[self.scope])


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=ROOT / "configs/server.yaml")
    cli.add_argument("--model", choices=MODELS, required=True)
    cli.add_argument("--scope", choices=METHODS, required=True,
                     help="Use line only for one centered line, word for a single word.")
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("images", type=Path, nargs="+")
    args = cli.parse_args()
    for path in args.images:
        if not path.is_file():
            cli.error(f"Missing image {path}")
    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    reader = EvidenceReader(cfg, args.model, args.scope, args.device)
    for i, path in enumerate(args.images):
        print(json.dumps(dict(index=i, **reader.read(path)), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

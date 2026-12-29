#!/usr/bin/env python3
"""Optional paragraph check for changes to words cut by the supplied image boundary."""

from argparse import ArgumentParser
import json
from pathlib import Path

from PIL import Image
import torch

from probe_spaced_blocks import commit
from read_checked import CheckedReader
from run_hncd_config import load_config
from ocr_mech.interventions.word_consensus import revise
from ocr_mech.report.evidence_tables import MODELS


def at_frame(size, box):
    width, height = size
    left, top, right, bottom = box
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError("Word box outside the supplied image")
    return left == 0 or top == 0 or right == width or bottom == height


def explain(raw, strict, checked, first, extra):
    """Require exact reconstruction of both stages before changing a word."""
    if len(raw) != len(strict) or len(strict) != len(checked):
        return None
    active = [e for e in first if strict[e["start"]:e["end"]] == e["new"]]
    if revise(raw, active) != strict or revise(strict, extra) != checked:
        return None
    if {e["start"] for e in active} & {e["start"] for e in extra}:
        return None
    changes = active + extra
    return changes if revise(raw, changes) == checked else None


def protect(ctx, size, raw, strict, checked, first, extra, limit):
    """Revert only edits to edge words. Leave whole-block rereads and list endings intact."""
    same = dict(pred=checked, removed=[], refused=False)
    if raw == checked:
        return dict(**same, route="same")
    changes = explain(raw, strict, checked, first, extra)
    if changes is None:
        return dict(**same, route="nonlocal")
    dropped = [e for e in changes if at_frame(size, e["box"])]
    if not dropped:
        return dict(**same, route="inside")
    kept = [e for e in changes if not at_frame(size, e["box"])]
    out = commit(ctx, raw, kept, limit) if kept else raw
    if out is None:
        return dict(pred=checked, removed=[], refused=True, route="budget")
    return dict(pred=out, removed=dropped, refused=False, route="revert")


class RecordWords:
    """Forward one normal inference while retaining the word boxes from its first pass."""

    def __init__(self, decoder):
        self.source = decoder
        self.first = None

    def __getattr__(self, name):
        return getattr(self.source, name)

    def predict(self, path, row, method, cache):
        result = self.source.predict(path, row, method, cache)
        if method == "printed_agreement":
            if self.first is not None:
                raise ValueError("Multiple first passes")
            self.first = result["edits"]
        return result


class FrameReader(CheckedReader):
    @torch.inference_mode()
    def read(self, path):
        if self.scope != "paragraph":
            raise ValueError("Expected a paragraph")
        recorder = RecordWords(self.decoder)
        try:
            self.decoder = recorder
            row = super().read(path)
        finally:
            self.decoder = recorder.source
        if recorder.first is None:
            raise ValueError("Missing first-pass boxes")
        with Image.open(path) as fp:
            result = protect(
                self.decoder.context, fp.size, row["original"], row["strict"], row["pred"],
                recorder.first, row["carried_changes"] + row["checked_changes"], self.limit,
            )
        return dict(model=self.model, scope=self.scope, method="frame_protected",
                    original=row["original"], strict=row["strict"], checked=row["pred"],
                    pp6_forwards=row["pp6_forwards"], **result)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--model", choices=MODELS, required=True)
    cli.add_argument("images", type=Path, nargs="+")
    args = cli.parse_args()
    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    reader = FrameReader(cfg, args.model, "paragraph", args.device)
    for i, path in enumerate(args.images):
        print(json.dumps(dict(index=i, **reader.read(path)), ensure_ascii=False), flush=True)

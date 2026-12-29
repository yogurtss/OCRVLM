#!/usr/bin/env python3
"""Transcribe one or more crops, protecting existing text outside verified changes."""

from argparse import ArgumentParser
import json
from pathlib import Path

from PIL import Image
import torch

import probe_trim_repair as punctuation
import read_edge_words as edges
from read_evidence import EvidenceReader, METHODS
import read_expanded as expansion
import read_ranked as rank
import row_end
from run_hncd_config import load_config
from ocr_mech.interventions import printed_words, word_consensus
from ocr_mech.report.evidence_tables import MODELS


PRIMARY = "checked"
ALL = "checked_all"
BUDGETS = {PRIMARY: rank.PRIMARY, ALL: expansion.PRIMARY}


def eligible(parent, edits):
    """Do not present edge candidates or overwritten words to the verifier."""
    return [e for e in edits if "support" in e and not edges.boundary(e)
            and parent[e["start"]:e["end"]] == e["old"]]


def integrate(ctx, image, parent, edits, limit):
    """Do not partially rewrite a paragraph if its modified text cannot be encoded."""
    new = expansion.prior.commit(ctx, parent, edits, limit) if edits else None
    before_end = new or parent
    result = row_end.protect(image, before_end)
    if result["pred"] != before_end:
        final = expansion.prior.commit(ctx, result["pred"], [], limit) or before_end
    else:
        final = before_end
    return dict(pred=final, before_end=before_end, added=len(edits) if new else 0,
                refused=int(bool(edits) and new is None), shortened=final != before_end)


def proposals(aux, image, raw, strict, method):
    if method == ALL:
        info = expansion.prepare(raw, strict, list(printed_words.detected_words(aux, image)))
        return dict(info, selected=info["words"])
    return rank.proposed(raw, strict, list(rank.locate(aux, image)), BUDGETS[method], aux)


class CheckedReader(EvidenceReader):
    """Same non-paragraph rules as EvidenceReader. The caller, not a classifier, sets scope."""

    def __init__(self, cfg, model, scope, device="cuda:0", *, method=PRIMARY):
        if method not in BUDGETS:
            raise ValueError("Unknown paragraph budget")
        super().__init__(cfg, model, scope, device)
        self.budget = method

    def _region(self, path):
        if self.scope != "paragraph":
            return super()._region(path)
        base = punctuation.transcribe(self, path)
        with Image.open(path) as fp:
            image = fp.convert("RGB")
        raw, strict, parent = base["original"], base["strict"], base["pred"]
        ctx = self.decoder.context
        info = proposals(self.decoder.line_ctc, image, raw, strict, self.budget)
        candidates = eligible(parent, info["edits"])
        detail = expansion.verify(ctx, image, raw, parent, candidates, self.limit, controls=False)
        result = detail["results"][expansion.PRIMARY]
        edits = edges.active(parent, result["pred"], candidates)
        combined = integrate(ctx, image, parent, edits, self.limit)
        if combined["before_end"] != result["pred"]:
            raise ValueError("Inconsistent spelling edits")
        if word_consensus.revise(strict, base["changes"]) != parent:
            raise ValueError("Unexpected change to the earlier paragraph")
        return dict(
            **combined, original=raw, strict=strict, carried=parent,
            checked_changes=edits, carried_changes=base["changes"],
            selected=info["selected"], words=info["words"], auxiliary_calls=info["auxiliary_calls"],
            first_checks=base["checks"], extra_checks=detail["checks"],
            blocked=result["refused"],
        )

    def read(self, path):
        output = super().read(path)
        return dict(output, requested=self.budget,
                    method=self.budget if self.scope == "paragraph" else METHODS[self.scope])


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--model", choices=MODELS, required=True)
    cli.add_argument("--scope", choices=METHODS, required=True)
    cli.add_argument("--all-words", action="store_true", help="Check every candidate word in a paragraph")
    cli.add_argument("images", type=Path, nargs="+")
    args = cli.parse_args()
    if args.all_words and args.scope != "paragraph":
        cli.error("--all-words requires --scope paragraph")
    for image in args.images:
        if not image.is_file():
            cli.error(f"Missing image at {image}")
    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    engine = CheckedReader(cfg, args.model, args.scope, args.device,
                           method=ALL if args.all_words else PRIMARY)
    for i, path in enumerate(args.images):
        print(json.dumps(dict(index=i, **engine.read(path)), ensure_ascii=False), flush=True)

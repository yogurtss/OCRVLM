#!/usr/bin/env python3
"""Confirm disputed word edges after restoring a small area of the original paragraph."""

from argparse import ArgumentParser
from collections import Counter
import json
import math
from pathlib import Path
import string

from PIL import Image, ImageOps
import torch

import read_expanded as proposals
from read_evidence import EvidenceReader
from run_hncd_config import load_config
from ocr_mech.interventions import printed_words, word_consensus
from ocr_mech.interventions.word_views import compact, one_edit, word_views
from ocr_mech.report.evidence_tables import MODELS


PRIMARY = "edge_near"
VIEWS = ("near", "blank", "far", "mirror", "both")
METHODS = (proposals.PRIMARY, "inner_only", *("edge_" + v for v in VIEWS))


def boundary(edit):
    i = one_edit(edit["old"], edit["new"])
    if i is None or len(edit["old"]) < 4:
        raise ValueError("Expected a single letter proposal")
    return "left" if i == 0 else "right" if i + 1 == len(edit["old"]) else None


def variants(image, edit):
    """Keep every center pixel and canvas dimension fixed, including the inserted gaps."""
    side = boundary(edit)
    if not side:
        raise ValueError("The changed letter is not at a word boundary")
    x, y, xx, yy = edit["box"]
    if image.mode != "RGB" or not (0 <= x < xx <= image.width and 0 <= y < yy <= image.height):
        raise ValueError("Invalid image or word coordinates")
    views, spec = word_views(image.crop((x, y, xx, yy)))
    center = views["spaced"]
    p = math.ceil((xx - x) / len(edit["old"]))
    base = Image.new("RGB", (center.width + 2 * p, center.height), tuple(spec["background"]))
    base.paste(center, (p, 0))
    a, b = max(0, x - p), min(image.width, xx + p)
    left = base.copy()
    right = base.copy()
    both = base.copy()
    if a < x:
        strip = image.crop((a, y, x, yy))
        for dest in (left, both):
            dest.paste(strip, (p - strip.width, 0))
    if xx < b:
        strip = image.crop((xx, y, b, yy))
        for dest in (right, both):
            dest.paste(strip, (p + center.width, 0))
    near, far = (left, right) if side == "left" else (right, left)
    offset = 0 if side == "left" else p + center.width
    flipped = ImageOps.mirror(near.crop((offset, 0, offset + p, near.height)))
    mirror = base.copy()
    mirror.paste(flipped, (offset, 0))
    return dict(near=near, far=far, blank=base, mirror=mirror, both=both, unpadded=center), p


def supported(text, predicted):
    return not predicted["truncated"] and compact(predicted["pred"]).strip(string.punctuation) == text


def active(parent, candidate, edits):
    kept = [e for e in edits if "support" in e and candidate[e["start"]:e["end"]] == e["new"]]
    if word_consensus.revise(parent, kept) != candidate:
        raise ValueError("Proposals do not explain this output")
    return kept


@torch.inference_mode()
def inspect(ctx, auxiliary, image, parent, kept, limit, *, controls=False):
    readings, accepted = [], []
    for edit in kept:
        if not boundary(edit):
            continue
        pictures, pad = variants(image, edit)
        names = ("unpadded", *VIEWS) if controls else ("near",)
        seen, pp = {}, {}
        for name in names:
            frame = pictures[name]
            seen[name] = next(ctx.greedy(ctx.prepare([frame], "text"), limit=48))
            if controls:
                pp[name] = dict(pred=auxiliary.read(frame)[0], truncated=False)
        if controls and not proposals.prior.supported(seen["unpadded"], edit["new"]):
            raise ValueError("Did not reproduce original crop support")
        accepted.append(edit)
        readings.append(dict(edit=edit, pad=pad, vlm=seen, pp6=pp))
    policies = METHODS[1:] if controls else (PRIMARY,)
    internal = [e for e in kept if not boundary(e)]
    decisions = {}
    for method in policies:
        edits = list(internal)
        if method.startswith("edge_"):
            key = method.removeprefix("edge_")
            for e, records in zip(accepted, readings, strict=True):
                if supported(e["new"], records["vlm"][key]):
                    edits.append(e)
        revised = proposals.prior.commit(ctx, parent, edits, limit) if edits else None
        decisions[method] = dict(pred=revised or parent, refused=int(bool(edits) and revised is None),
                                 added=len(edits) if revised else 0)
    return dict(readings=readings, decisions=decisions)


def outcomes(observations):
    """Count exact old and new word matches. Keep unrecognized or truncated output separate."""
    values = Counter()
    for row in observations:
        edit = row["edit"]
        values["n"] += 1
        for key in ("vlm", "pp6"):
            for name in ("unpadded", *VIEWS):
                record = row[key][name]
                match = next((k for k in ("old", "new") if supported(edit[k], record)), "other")
                values[key + "_" + name + "_" + match] += 1
        for name in ("unpadded", *VIEWS):
            for match in ("old", "new"):
                if all(supported(edit[match], row[k][name]) for k in ("vlm", "pp6")):
                    values["joint_" + name + "_" + match] += 1
    return values


class EdgeReader(EvidenceReader):
    """Only the primary extra view is generated. Other views are counterfactual controls."""

    def _region(self, path):
        if self.scope != "paragraph":
            raise ValueError("Expected a paragraph")
        base = super()._region(path)
        with Image.open(path) as fp:
            image = fp.convert("RGB")
        raw, parent = base["original"], base["pred"]
        ctx = self.decoder.context
        regions = list(printed_words.detected_words(self.decoder.line_ctc, image))
        info = proposals.prepare(raw, parent, regions)
        detail = proposals.verify(ctx, image, raw, parent, info["edits"], self.limit, controls=False)
        expanded = detail["results"][proposals.PRIMARY]
        kept = active(parent, expanded["pred"], info["edits"])
        result = inspect(ctx, None, image, parent, kept, self.limit)
        return dict(**result["decisions"][PRIMARY], parent=parent, original=raw,
                    expanded=expanded["pred"], auxiliary_calls=info["auxiliary_calls"],
                    checks=detail["checks"] + len(result["readings"]))

    def read(self, path):
        return dict(super().read(path), requested="edge", method=PRIMARY)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--model", choices=MODELS, required=True)
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("images", type=Path, nargs="+")
    args = cli.parse_args()
    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    engine = EdgeReader(cfg, args.model, "paragraph", args.device)
    for i, path in enumerate(args.images):
        print(json.dumps(dict(index=i, **engine.read(path)), ensure_ascii=False), flush=True)

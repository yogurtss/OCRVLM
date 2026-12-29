#!/usr/bin/env python3
"""Consider additional single-letter alternatives, leaving existing block decisions intact."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path

from PIL import Image
import torch

import probe_spaced_blocks as prior
from read_evidence import EvidenceReader
from run_hncd_config import load_config
from ocr_mech.interventions import printed_words, word_consensus
from ocr_mech.interventions.word_views import one_edit, word_views
from ocr_mech.report.evidence_tables import MODELS


PARENT = "spaced_check"
PRIMARY = "expanded_spaced"
VIEWS = dict(expanded_spaced="spaced", expanded_gap="gap", expanded_padded="padded")
METHODS = (*VIEWS, "two_votes", "three_votes", "three_spaced", "either_gap")


def remaining(raw, parent, claims):
    """Keep only new positions and a single source crop per proposed edit."""
    old = claims["agreement"]
    used = [e for e in old if parent[e["start"]:e["end"]] == e["new"]]
    if word_consensus.revise(raw, used) != parent:
        return []
    blocked = {e["start"] for e in old}
    boxes = {tuple(e["box"]) for e in old}
    votes = defaultdict(set)
    for name in word_consensus.EVIDENCE:  # BGR diagnostic is deliberately excluded.
        for e in claims[name]:
            a, b, src, tgt, box = (e[k] for k in ("start", "end", "old", "new", "box"))
            if a in blocked or tuple(box) in boxes:
                continue
            i = one_edit(src, tgt)
            if (raw[a:b] != src or i is None or not src.isascii() or not src.isalpha()
                    or len(src) < 4 or src[i].islower() != tgt[i].islower()):
                continue
            votes[a, b, src, tgt, tuple(box)].add(name)
    proposals = [dict(start=a, end=b, old=src, new=tgt, box=list(box), support=sorted(v))
                 for (a, b, src, tgt, box), v in votes.items() if len(v) >= 2]
    locations = Counter(e["start"] for e in proposals)
    crops = Counter(tuple(e["box"]) for e in proposals)
    return [e for e in proposals if locations[e["start"]] == crops[tuple(e["box"])] == 1]


def prepare(raw, parent, regions):
    claims = word_consensus.proposals(raw, regions)
    edits = remaining(raw, parent, claims)
    word_consensus.revise(raw, [*claims["agreement"], *edits])
    n = sum(len(r["words"]) for r in regions)
    return dict(edits=edits, existing=claims["agreement"], words=n, strips=len(regions),
                auxiliary_calls=len(regions) + 3 * n)


def accepts(method, edit, records):
    def supported(name):
        return prior.supported(records[name], edit["new"])

    if method in VIEWS:
        return supported(VIEWS[method])
    if method == "two_votes":
        return True
    if method in ("three_votes", "three_spaced"):
        return len(edit["support"]) >= 3 and (method == "three_votes" or supported("spaced"))
    if method == "either_gap":
        return supported("spaced") or supported("gap")
    raise ValueError("Unknown verification rule")


@torch.inference_mode()
def verify(ctx, pixels, raw, parent, edits, limit, *, controls):
    """Verify only the automatically localized disputed words. No proposal is supplied to the VLM."""
    methods = METHODS if controls else (PRIMARY,)
    views = tuple(VIEWS.values()) if controls else (VIEWS[PRIMARY],)
    allowed = bool(edits) and all(
        prior.commit(ctx, text, [], limit) == text for text in {raw, parent}
    )
    reads = []
    if allowed:
        for e in edits:
            x, y, xx, yy = e["box"]
            if not (0 <= x < xx <= pixels.width and 0 <= y < yy <= pixels.height):
                raise ValueError("Source crop out of bounds")
            if min(xx - x, yy - y) < 2:
                reads.append({})
                continue
            panels = word_views(pixels.crop((x, y, xx, yy)))[0]
            reads.append({name: next(ctx.greedy(ctx.prepare([panels[name]], "text"), limit=48))
                          for name in views})
    results = {}
    for method in methods:
        chosen = [e for e, r in zip(edits if allowed else (), reads, strict=True)
                  if r and accepts(method, e, r)]
        revised = prior.commit(ctx, parent, chosen, limit) if chosen else None
        refused = (bool(edits) and not allowed) or (bool(chosen) and revised is None)
        results[method] = dict(pred=revised or parent, added=len(chosen) if revised else 0,
                               refused=int(refused))
    return dict(results=results, reads=reads, checks=sum(bool(v) for v in reads))


class ExpandedReader(EvidenceReader):
    """Image-only entry point for the proposed extension to paragraph transcription."""

    def _region(self, path):
        if self.scope != "paragraph":
            raise ValueError("Use a paragraph crop")
        base = super()._region(path)
        with Image.open(path) as fp:
            im = fp.convert("RGB")
        raw, parent = base["original"], base["pred"]
        regions = list(printed_words.detected_words(self.decoder.line_ctc, im))
        plan = prepare(raw, parent, regions)
        result = verify(self.decoder.context, im, raw, parent, plan["edits"],
                        self.limit, controls=False)
        return dict(**result["results"][PRIMARY], original=raw, parent=parent,
                    auxiliary_calls=plan["auxiliary_calls"], checks=result["checks"])

    def read(self, path):
        return dict(super().read(path), requested="expanded", method=PRIMARY)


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
    engine = ExpandedReader(cfg, args.model, "paragraph", args.device)
    for i, path in enumerate(args.images):
        print(json.dumps(dict(index=i, **engine.read(path)), ensure_ascii=False), flush=True)

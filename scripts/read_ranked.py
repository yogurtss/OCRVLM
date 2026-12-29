#!/usr/bin/env python3
"""Allocate a fixed word-checking budget by PP6 character certainty within each paragraph."""

from argparse import ArgumentParser
import json
from math import ceil, isfinite
from pathlib import Path

from PIL import Image
import torch

import read_expanded as policy
from read_evidence import EvidenceReader
from run_hncd_config import load_config
from ocr_mech.interventions import printed_words, word_consensus
from ocr_mech.report.evidence_tables import MODELS


PRIMARY = "weak_eighth"
RANKS = (PRIMARY, "strong_eighth", "uniform_eighth", "weak_quarter", "disagreements")
METHODS = (*RANKS, policy.PRIMARY)


def confidence(probs):
    """For each greedy nonblank run, use the peak probability of its emitted symbol."""
    maximum, labels = probs.max(dim=-1)
    labels, repeats = labels.unique_consecutive(return_counts=True)
    scores = maximum.float().tolist()
    results = []
    start = 0
    for label, count in zip(labels.tolist(), repeats.tolist(), strict=True):
        if label:
            strength = max(scores[start:start + count])
            if not isfinite(strength) or not 0 <= strength <= 1:
                raise ValueError("Expected CTC probabilities")
            results.append(strength)
        start += count
    return results


class WithConfidence:
    """Expose the same recognized lines and keep only the current line's emitted confidences."""

    def __init__(self, reader):
        self.reader = reader
        self.processor = reader.processor

    def read(self, image):
        text, probs = self.reader.read(image)
        self.peaks = confidence(probs)
        return text, probs


def locate(reader, image):
    wrapped = WithConfidence(reader)
    for line in printed_words.locate_words(wrapped, image):
        if line["words"] and len(wrapped.peaks) != len(line["text"]):
            raise ValueError("Character emissions cannot be aligned")
        for word in line["words"]:
            a, b = word["span"]
            word["strength"] = min(wrapped.peaks[a:b])
        yield line


def subset(values, method):
    if method not in RANKS:
        raise ValueError("Unknown candidate budget")
    if not values or method == "disagreements":
        return set()
    n = len(values)
    budget = ceil(n / (4 if method == "weak_quarter" else 8))
    if method == "uniform_eighth":
        return {int((j + 0.5) * n / budget) for j in range(budget)}
    order = sorted(range(n), key=values.__getitem__, reverse=method == "strong_eighth")
    return set(order[:budget])


def allocation(text, regions, method):
    """Retain every possible mismatch, then sample among exact localized agreements."""
    candidates = word_consensus.index(text)
    block = " ".join(line["text"] for line in regions)
    offset = 0
    always, matching, values = set(), [], []
    for i, line in enumerate(regions):
        for j, word in enumerate(line["words"]):
            start, end = word["span"]
            if line["text"][start:end] != word["line"]:
                raise ValueError("Stale word span")
            neighbors = word_consensus.context(block, offset + start, offset + end)
            m = word_consensus.locate(neighbors, candidates, word["line"])
            if m is None or m[0] != word["line"]:
                always.add((i, j))
            else:
                values.append(word["strength"])
                matching.append((i, j))
        offset += len(line["text"]) + 1
    return always | {matching[j] for j in subset(values, method)}


def proposed(raw, parent, regions, method, reader=None):
    """With a reader, only selected word crops are ever sent to the model."""
    selected = allocation(raw, regions, method)
    active = []
    for i, line in enumerate(regions):
        words = []
        for j, word in enumerate(line["words"]):
            if (i, j) in selected:
                preds = (printed_words.read_crop(reader, word["crop"]) if reader is not None
                         else {k: word[k] for k in word_consensus.READINGS if k != "line"})
                words.append(dict(word, **preds))
        active.append(dict(line, words=words))
    info = policy.prepare(raw, parent, active)
    total = sum(len(r["words"]) for r in regions)
    return dict(info, words=total, selected=len(selected))


class RankedReader(EvidenceReader):
    def _region(self, path):
        if self.scope != "paragraph":
            raise ValueError("Expected a paragraph")
        base = super()._region(path)
        with Image.open(path) as fp:
            pixels = fp.convert("RGB")
        raw, parent = base["original"], base["pred"]
        pp6 = self.decoder.line_ctc
        regions = list(locate(pp6, pixels))
        info = proposed(raw, parent, regions, PRIMARY, pp6)
        outcome = policy.verify(self.decoder.context, pixels, raw, parent, info["edits"], self.limit,
                                controls=False)
        return dict(**outcome["results"][policy.PRIMARY], original=raw, parent=parent,
                    selected=info["selected"], words=info["words"], checks=outcome["checks"],
                    auxiliary_calls=info["auxiliary_calls"])

    def read(self, path):
        return dict(super().read(path), method=PRIMARY, requested="ranked")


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
    engine = RankedReader(cfg, args.model, "paragraph", args.device)
    for i, path in enumerate(args.images):
        print(json.dumps(dict(index=i, **engine.read(path)), ensure_ascii=False), flush=True)

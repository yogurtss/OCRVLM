#!/usr/bin/env python3
"""Check a repeated symbol change against the table's own printed column widths."""

from argparse import ArgumentParser
from collections import defaultdict
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
from statistics import median
import unicodedata as ud

import numpy as np
from PIL import Image
import torch

import read_table_width as width_check
from run_hncd_config import load_config
from ocr_mech.interventions import table_reflow as tr
from ocr_mech.report.evidence_tables import MODELS


def grid(ink, axis, cells):
    # Rule lines have sustained ink along most of the orthogonal dimension.
    z = np.flatnonzero(np.percentile(ink, 20, axis=axis) >= 20)
    if not len(z):
        return []
    pieces = np.split(z, np.flatnonzero(np.diff(z) > 1)+1)
    n = ink.shape[1-axis]
    scale = n/cells
    if len(pieces) != cells+1 or max(map(len, pieces)) > .25*scale:
        return []
    marks = [int(round(median(x))) for x in pieces]
    if marks[0] > n*.1 or marks[-1] < n*.9 or min(np.diff(marks)) < 12:
        return []
    return marks


def measure(image, matrix):
    if not matrix or len({len(row) for row in matrix}) != 1 or not all(
            h == w == 1 for row in matrix for h, w, _ in row):
        return {}
    ink = 255-np.asarray(image.convert("L"), dtype=float)
    lines, columns = grid(ink, 1, len(matrix)), grid(ink, 0, len(matrix[0]))
    if not lines or not columns:
        return {}
    sizes = {}
    for i, (a, b) in enumerate(zip(lines, lines[1:])):
        for j, (c, d) in enumerate(zip(columns, columns[1:])):
            inset = max(2, int(.08*min(b-a, d-c)))
            cell = ink[a+inset:b-inset, c+inset:d-inset]
            y, x = np.where(cell > max(24, cell.max()*.5))
            if len(x) and x.min() and y.min() and x.max()+1 < cell.shape[1] and y.max()+1 < cell.shape[0]:
                sizes[i, j] = (int(np.ptp(x)+1), int(np.ptp(y)+1))
    return sizes


def fit_width(a, b, sites, measures):
    """Estimate advances from other, uncontested CJK-only cells on each row."""
    errors = []
    for i, j in sites:
        u, v = a[i][j][2], b[i][j][2]
        if not re.fullmatch(r"[\u3400-\u9fff\uff01-\uff5e\x21-\x7e]+", u):
            continue
        if not re.search(r"[\u3400-\u9fff]", u) or tr.compact(u) != tr.compact(v) or (i, j) not in measures:
            continue
        size, height = measures[i, j]
        estimates = []
        for col, (_, _, text) in enumerate(a[i]):
            if (col != j and re.fullmatch(r"[\u3400-\u9fff]{2,}", text) and b[i][col][2] == text
                    and (i, col) in measures):
                w, h = measures[i, col]
                if max(h, height) <= 1.25*min(h, height):
                    estimates.append(w/len(text))
        if len(estimates) < 2 or max(estimates) > min(estimates)*1.25:
            continue
        target = size/median(estimates)

        def err(s):
            return abs(target-sum(1 if ud.east_asian_width(c) in "FW" else .5 for c in s))

        if err(u) != err(v):
            errors.append((i, j, target, err(u), err(v)))
    return errors


def markers(a, b):
    hits = defaultdict(set)
    alternatives = defaultdict(set)
    for i, (row, other) in enumerate(zip(a, b, strict=True)):
        for j, (x, y) in enumerate(zip(row, other, strict=True)):
            u, v = x[2], y[2]
            if u == v:
                continue
            for typ, lo, hi, start, stop in SequenceMatcher(None, u, v, autojunk=False).get_opcodes():
                if typ != "replace" or hi-lo != stop-start:
                    continue
                for h, (p, q) in enumerate(zip(u[lo:hi], v[start:stop], strict=True)):
                    alternatives[p].add(q)
                    if p != q and all(ud.category(c)[0] in "PS" or ud.category(c) == "Lm" for c in (p, q)):
                        hits[p, q].add((i, j, lo+h))
    return {k: sorted(v) for k, v in hits.items() if len({(i, j) for i, j, _ in v}) >= 2
            and len(alternatives[k[0]]) == 1}



POLICIES = ("keep", "half", "full", "fit", "stable", "combined")
SPECIAL = re.compile(r"<[^<>]*>|&(?:\w+|#\d+|#x[0-9A-Fa-f]+);")


def repeated(image, original, revised):
    """Require a new symbol with an unambiguous one-to-one source in multiple cells."""
    if original == revised:
        return []
    a, b = tr.layout(original), tr.layout(revised)
    if not a or tr.topology(a) != tr.topology(b):
        return []
    options = markers(a, b)
    if not options:
        return []
    measures = measure(image, a)
    answer = []
    reserved = "".join(SPECIAL.findall(revised))
    for (x, y), hits in options.items():
        if (original.count(y) or y in reserved or revised.count(y) != len(hits)
                or revised.count(y) != original.count(x)-revised.count(x)
                or any(c in "<>&" for c in (x, y))):
            continue
        sites = sorted({(i, j) for i, j, _ in hits})
        variant = tr.compact(x) == tr.compact(y)
        evidence = fit_width(a, b, sites, measures) if variant else []
        answer.append(dict(old=x, new=y, count=len(hits), cells=sites, width=variant, evidence=evidence))
    return answer


def reverse(obs, policy):
    if policy == "keep":
        return True
    if policy in ("half", "full"):
        return obs["width"] and (ud.east_asian_width(obs["old"]) in "FW") == (policy == "full")
    if policy not in ("fit", "stable", "combined"):
        raise ValueError("Unknown policy")
    if not obs["width"]:
        return policy in ("stable", "combined")
    return sum(a-b for _, _, _, a, b in obs["evidence"]) < 0


def evaluate(image, original, revised):
    evidence = repeated(image, original, revised)
    result = {}
    for mode in POLICIES:
        mapping = {v["new"]: v["old"] for v in evidence if reverse(v, mode)}
        proposal = revised.translate(str.maketrans(mapping))
        if proposal != revised:
            if SPECIAL.findall(proposal) != SPECIAL.findall(revised):
                raise ValueError("A symbol inside markup changed")
            if tr.topology(tr.layout(proposal)) != tr.topology(tr.layout(revised)):
                raise ValueError("A symbol edit changed cell boundaries")
        result[mode] = proposal
    repair = width_check.check(image, result["stable"])
    result["combined"] = repair["pred"]
    return dict(predictions=result, markers=evidence, line_check=repair["status"])


class MarkerReader(width_check.CheckedReader):
    def __init__(self, cfg, model, device="cuda:0"):
        super().__init__(cfg, model, "table", device)

    def read(self, path):
        result = super().read(path)
        before = result["pred"]
        with Image.open(path) as image:
            checks = evaluate(image.convert("RGB"), result["original"], before)
        return dict(result, requested="table_markers", method="table_markers", before_markers=before,
                    pred=checks["predictions"]["combined"], markers=checks["markers"],
                    line_check=checks["line_check"])


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--model", choices=MODELS, required=True)
    cli.add_argument("images", type=Path, nargs="+")
    opts = cli.parse_args()
    cfg = load_config(opts.config)
    torch.manual_seed(cfg["seed"])
    if opts.device.startswith("cuda"):
        torch.cuda.set_device(opts.device)
    app = MarkerReader(cfg, opts.model, opts.device)
    for i, path in enumerate(opts.images):
        print(json.dumps(dict(index=i, **app.read(path)), ensure_ascii=False), flush=True)

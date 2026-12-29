#!/usr/bin/env python3
"""Measure grid misreads in a frozen recognizer with no decoded-character feedback."""

from argparse import ArgumentParser
from itertools import groupby
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageFont
import torch

import probe_grid_auxiliary as auxiliary
from probe_rule_layout import selected
from run_hncd_config import load_config
from ocr_mech.adapters import ctc
from ocr_mech.config import digest, read, save
from ocr_mech.data import rule_layout
from ocr_mech.data.server import read_rows
from ocr_mech.data.single_reader import pixel_hash
from ocr_mech.interventions import line_prefilter
from ocr_mech.metrics.behavior import distance
from ocr_mech.metrics.first_separator import count
from ocr_mech.metrics.stop_probe import _estimate
from ocr_mech.report.evidence_tables import MODELS, write_table


NATURAL = {"vis_recheck": 23, "vis_grid": 18, "vis_transfer": 37, "vis_followup": 41}
LAYOUT = {
    "add_vertical": {"vertical": 1, "plain": -1},
    "close_cells": {"full": 1, "vertical": -1},
    "v_by_h": {"full": 1, "vertical": -1, "horizontal": -1, "plain": 1},
    "continuity": {"vertical": 1, "broken": -1},
    "continuity_closed": {"full": 1, "broken_full": -1},
    "add_alone": {"middle": 1, "plain": -1},
    "add_to_others": {"vertical": 1, "others": -1},
    "interaction": {"vertical": 1, "others": -1, "middle": -1, "plain": 1},
}


def center_rule(views):
    """Add the middle vertical stroke to two backgrounds with identical ink increments."""
    a = np.asarray(views["plain"])
    b = np.asarray(views["vertical"])
    changed = (a != b).any(-1)
    side = a.shape[1] // 2
    middle = changed.copy()
    middle[:, :side - 1] = False
    middle[:, side + 1:] = False
    if middle.sum() != 128 or changed.sum() != 13 * 128:
        raise ValueError("Unexpected grid geometry")
    isolated = np.where(middle[..., None], b, a)
    rest = np.where(middle[..., None], a, b)
    if not np.array_equal(isolated.astype(int) - a, b.astype(int) - rest):
        raise ValueError("Different stroke changes")
    return dict(views, middle=Image.fromarray(isolated), others=Image.fromarray(rest))


def collapse(path, alphabet):
    return "".join(alphabet[i] for i, _ in groupby(path) if i != 0)


def describe(text, gt):
    bounds = [m.start() for m in re.finditer("[一-鿿]", text)]
    mid = text[bounds[5] + 1:bounds[6]] if len(bounds) >= 7 else ""
    stats = dict(**count(text), han=len(bounds), middle_mark=count(mid)["any_mark"])
    if gt is not None:
        stats.update(edits=distance(gt, text), stripped_edits=distance(gt, re.sub("[|｜]", "", text)))
    return stats


def comparisons(form, rows, contrasts, **extra):
    names = {name: {name: 1} for name in rows[0]}
    for name, weights in {**names, **contrasts}.items():
        for metric in next(iter(rows[0].values())):
            values = [sum(r[k][metric] * w for k, w in weights.items()) for r in rows]
            yield dict(form=form, n=len(rows), **extra, name=name, metric=metric,
                       total=sum(values), **_estimate(values))


class Probe:
    def __init__(self, args, cfg):
        self.args = args
        self.cfg = cfg
        self.inputs = {rule_layout.__file__: digest(rule_layout.__file__)}
        self.reader = None
        self.spec = dict(auxiliary.protocol(args), driver=digest(__file__))

    def observe(self, form, key, views):
        path = self.args.output / form / (key + ".json")
        pixels = {k: pixel_hash(v) for k, v in views.items()}
        spec = dict(self.spec, form=form, key=key, pixels=pixels)
        if not path.exists() and not self.args.cached:
            if self.reader is None:
                root = self.cfg["optional_methods"]["evidence_lines"]["root"]
                self.reader = ctc.LineCTC(root, self.args.device)
                if self.reader.model.training or any(p.requires_grad for p in self.reader.model.parameters()):
                    raise ValueError("Expected a frozen CTC model")
            records = {}
            for name, image in views.items():
                text, probs = self.reader.read(image)
                ids = probs.argmax(-1).tolist()
                if collapse(ids, self.reader.chars) != text:
                    raise ValueError("Mismatch with direct CTC output")
                records[name] = dict(pred=text, ids=ids)
            save(path, dict(spec=spec, records=records))
        data = read(path)
        if data["spec"] != spec or data["records"].keys() != views.keys():
            raise ValueError("Different image or reader")
        self.inputs[str(path)] = digest(path)
        return data["records"]

    def layout(self, bench):
        font = ImageFont.truetype(self.args.font, 44)
        self.inputs[font.path] = digest(font.path)
        source = bench / "evidence_lines/vis_followup.jsonl"
        self.inputs[str(source)] = digest(source)
        documents = list(selected(bench, source))
        if len(documents) != 76:
            raise ValueError("Missing layout documents")
        for form in ("hand", "typed"):
            results, drift = [], 0
            for key, im, text, edges in documents:
                ref = text if form == "typed" else None
                cells = rule_layout.typed(text, font) if ref else rule_layout.handwriting(im, edges)
                views = rule_layout.variants(cells)
                pixels = {k: pixel_hash(v) for k, v in views.items()}
                for model in MODELS:
                    path = self.args.root / "layout-cpu" / model / form / (key + ".json")
                    self.inputs[str(path)] = digest(path)
                    old = read(path)["protocol"]
                    if (old["pixels"], old["ref"], old["id"], old["device"]) != (pixels, ref, key, "cpu"):
                        raise ValueError("Previous generation used different source pixels")
                records = self.observe(form, key, center_rule(views))
                drift += records["repeat"] != records["vertical"]
                results.append({k: describe(v["pred"], ref) for k, v in records.items()})
                if len(results) % 10 == 0:
                    print(form, len(results), flush=True)
            yield from comparisons(form, results, LAYOUT, repeat_drift=drift)

    def handwriting(self, bench):
        aux = self.args.root / "aux-grid-cpu"
        inputs = aux / "inputs.json"
        self.inputs[str(inputs)] = digest(inputs)
        info = read(inputs)
        if info["settings"] != auxiliary.protocol(self.args):
            raise ValueError("Different PP6 setup")
        for suite, count_expected in NATURAL.items():
            source = bench / "evidence_lines" / (suite + ".jsonl")
            path = aux / (suite + ".json")
            dataset = read_rows(source)
            self.inputs[str(source)] = digest(source)
            settings = dict(self.spec, suite=suite, manifest=self.inputs[str(source)])
            settings.pop("driver")
            prior = auxiliary.cached(path, settings, dataset, self.inputs)
            if self.inputs[str(path)] != info["inputs"][str(path)]:
                raise ValueError("Changed prior PP6 outputs")
            if len({r["group_id"] for r in dataset}) != len(dataset):
                raise ValueError("Expected one line per document")
            records, exposed, drift = [], [], 0
            for row in dataset:
                key = row["sample_id"]
                with Image.open(bench / row["image"]) as f:
                    image = f.convert("RGB")
                old = prior[key]
                chosen, meta = auxiliary.views(image)
                if any(old[k] != v for k, v in meta.items()):
                    raise ValueError("Different PP6 pixels")
                other, saved = line_prefilter.prepare_line(image)
                if saved["masked_input"]:
                    folder = "separator-dev" if suite in ("vis_recheck", "vis_grid") else "separator-test"
                    for model in MODELS:
                        path = self.args.root / folder / suite / model / (key + ".json")
                        self.inputs[str(path)] = digest(path)
                        cfg = read(path)["protocol"]
                        if cfg["input"] != meta["pixels"] or cfg["prefilter"] != saved:
                            raise ValueError("Different separation conditions")
                    item = self.observe(suite, key, dict(raw=image, masked=other, grid=chosen))
                    words = {k: v["pred"] for k, v in item.items()}
                    drift += words["raw"] != old["raw"] or words["grid"] != old["pred"]
                else:
                    words = dict(raw=old["raw"], masked=old["raw"], grid=old["pred"])
                result = {k: describe(v, row["gt"]) for k, v in words.items()}
                records.append(result)
                if saved["masked_input"]:
                    exposed.append(result)
            if len(exposed) != count_expected:
                raise ValueError("Exposure count changed")
            print(suite, len(exposed), "masks", drift, "differences", flush=True)
            for name, rows in (("all", records), ("exposed", exposed)):
                yield from comparisons(suite, rows, {
                    "isolation": {"masked": 1, "raw": -1},
                    "protection": {"grid": 1, "masked": -1},
                }, subset=name, prior_drift=drift)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument("--root", type=Path, default=Path("runs/evidence"))
    parser.add_argument("--font", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cached", action="store_true")
    args = parser.parse_args()
    args.device = "cpu"
    config = load_config(args.config)
    torch.manual_seed(config["seed"])
    probe = Probe(args, config)
    directory = Path(config["bench_root"])
    table = [*probe.handwriting(directory), *probe.layout(directory)]
    dest = args.output / "effects.csv"
    print(write_table(table, dest), "paired results")
    save(dest.with_suffix(".inputs.json"), dict(inputs=probe.inputs, spec=probe.spec, output=digest(dest)))

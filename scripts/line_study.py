"""Provenance checks shared by frozen, raw-line intervention experiments."""

from __future__ import annotations

from argparse import ArgumentParser
import gc
from pathlib import Path

from PIL import Image
import torch

import probe_glyph_calibration as baseline
from run_hncd_config import load_config
from ocr_mech.adapters import context_lines, context_paddle
from ocr_mech.config import digest, read, save
from ocr_mech.data.single_reader import pixel_hash
from ocr_mech.report.evidence_tables import MODELS, write_table


SUITES = dict(
    baseline.SETS,
    vis_dev=("history", ("vis_dev",)),
    fresh375=("center", ("vis_extent", "vis_cover", "hwdb_extent")),
    followup=("center", ("vis_followup", "hwdb_followup")),
    cells=("cells", ("vis_cells", "hwdb_cells")),
)


def parser(description, groups):
    cli = ArgumentParser(description=description)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--groups", nargs="+", choices=groups, required=True)
    cli.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    cli.add_argument("--root", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--limit", type=int)
    cli.add_argument("--cached", action="store_true")
    return cli


def load_image(directory, row):
    with Image.open(Path(directory) / row["image"]) as im:
        rgb = im.convert("RGB")
    pixels = pixel_hash(rgb)
    if row.get("pixel_sha256") and row["pixel_sha256"] != pixels:
        raise ValueError(f"Image content changed for {row['sample_id']}")
    return rgb, pixels


def datasets(cfg, args, model, group, inputs):
    prefix, suites = SUITES[group]
    seen = set()
    for suite in suites:
        folder = args.root / prefix / suite
        rows, records, weights = baseline.original(cfg, folder, model, inputs)
        if seen.intersection(records) or any(
            not k or Path(k).name != k or k == ".." for k in records
        ):
            raise ValueError("Repeated or invalid line ID")
        seen.update(records)
        if not rows or len({r["source"] for r in rows}) != 1:
            raise ValueError("Expected one source per suite")
        inputs[str(folder / model / "run.json")] = digest(folder / model / "run.json")
        yield folder, rows, records, weights


class Reader:
    """Load a single frozen model only when a trace is missing."""

    def __init__(self, cfg, args, model, inputs, code):
        self.ctx = None
        self.model = model
        self.args = args
        self.inputs = inputs
        self.protocol = dict(
            device=args.device, model=cfg["models"][model], seed=cfg["seed"],
            runtime=cfg["runtime"], code=[digest(p) for p in (
                __file__, baseline.__file__, context_lines.__file__, context_paddle.__file__, *code
            )],
        )

    def observe(self, suite, key, parameters, run):
        path = self.args.output / suite / self.model / (key + ".json")
        signature = dict(self.protocol, id=key, suite=suite, **parameters)
        if not path.exists() and not self.args.cached:
            if self.ctx is None:
                self.ctx = context_lines.line_context(
                    signature["model"], signature["runtime"], signature["device"]
                )
                if self.ctx.model.training or any(
                    p.requires_grad for p in self.ctx.model.parameters()
                ):
                    raise ValueError("Expected a frozen recognizer in eval mode")
            save(path, dict(protocol=signature, result=run(self.ctx)))
        record = read(path)
        if record["protocol"] != signature:
            raise ValueError(f"Stale result at {path}")
        self.inputs[str(path)] = digest(path)
        return record["result"]


def run(args, driver, metrics, code, evaluate):
    if args.limit is not None and args.limit < 1:
        raise ValueError("Pilot size must be positive")
    for names in (args.models, args.groups):
        if len(names) != len(set(names)):
            raise ValueError("Repeated models or groups")
    if args.output.resolve() in {(args.root / SUITES[g][0]).resolve() for g in args.groups}:
        raise ValueError("Use a separate output directory")
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    paths = (driver, *(module.__file__ for module in code))
    files = [*paths, metrics.__file__, args.config, __file__, baseline.__file__,
             context_lines.__file__, context_paddle.__file__]
    inputs = {str(p): digest(p) for p in files}
    results = []
    for model in args.models:
        reader = Reader(cfg, args, model, inputs, paths)
        for group in args.groups:
            for score in evaluate(cfg, args, reader, group):
                results.append(dict(group=group, model=model, device=args.device,
                                    pilot_limit=args.limit, **score))
        del reader
        gc.collect()
        if args.device.startswith("cuda") and not args.cached:
            torch.cuda.empty_cache()
    path = args.output / ("pilot.csv" if args.limit else "scores.csv")
    print(write_table(results, path), "comparisons")
    save(path.with_suffix(".inputs.json"), dict(inputs=inputs, output=digest(path)))

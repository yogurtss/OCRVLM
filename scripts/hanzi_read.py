"""Blind glyph, independent PP6 or VLM-assisted line reading. No target annotations."""

from argparse import ArgumentParser
from pathlib import Path

from run_hncd_config import load_config

from ocr_mech.experiments import classical as job
from ocr_mech.interventions import hanzi_review
from ocr_mech.metrics import hanzi_cells


def setup(args, cfg):
    if args.reader == "template":
        settings = {
            "code": job.files([hanzi_cells.__file__]),
            "fonts": [job.digest(p) for p in args.fonts],
        }
        bank = hanzi_cells.HanziBank(args.fonts)
        return settings, lambda r: bank.read(job.image_of(r))
    if args.reader == "pp6":
        from ocr_mech.adapters import ctc

        model = ctc.LineCTC(cfg["optional_methods"]["evidence_lines"]["root"], "cpu")
        settings = {"revision": ctc.REVISION, "code": job.files([ctc.__file__]), "device": "cpu"}
        return settings, lambda r: {"pred": model.read(job.image_of(r))[0]}

    spec = job.model_spec(cfg, args.reader, args.device)
    reads = args.root / "reads" / args.reader / "native"
    if job.read(reads / "settings.json")["spec"] != spec:
        raise ValueError("Different readers")
    limit = cfg["runtime"]["max_new_tokens"]["text"]
    masks = args.root / "hanzi" / "template"
    settings = {
        "spec": spec,
        "code": job.files([hanzi_review.__file__]),
        "reads": job.digest(reads / "settings.json"),
        "cells": job.digest(masks / "settings.json"),
    }
    ctx = job.reader(cfg, args.reader, args.device)

    def run(r):
        return hanzi_review.review(
            ctx, job.image_of(r), job.record(reads, r), job.record(masks, r), limit
        )

    return settings, run


def main(args):
    cfg = load_config(args.config)
    folder = args.root / "hanzi" / args.reader
    settings, run = setup(args, cfg)
    settings["entry"] = job.digest(__file__)
    job.settings(folder, settings)
    rows = job.roster(args.root, Path(cfg["bench_root"]), "hanzi")
    for i, r in enumerate(rows, 1):
        job.record(folder, r, lambda row=r: run(row))
        if i % 50 == 0 or i == len(rows):
            print(args.reader, i, len(rows), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/classical"))
    cli.add_argument("--reader", choices=["template", "pp6", "paddle18", "paddle16"], required=True)
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument(
        "--fonts",
        type=Path,
        nargs="+",
        default=[
            Path("/mnt/c/Windows/Fonts") / name for name in ("msyh.ttc", "simhei.ttf", "simsun.ttc")
        ],
    )
    main(cli.parse_args())

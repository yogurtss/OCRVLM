#!/usr/bin/env python3
"""Can splitting an unrelated word account for a teacher-forced preference flip?"""

import argparse
import csv
import os
import sys
from pathlib import Path
from statistics import fmean

import torch
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from summarize_annotated_lines import load_reports

from ocr_mech.adapters.context_paddle import ContextPaddle
from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.experiments.merge_probe import matched_paths
from ocr_mech.interventions.focus_replay import paired
from ocr_mech.metrics.faithful import contrast
from ocr_mech.metrics.public_mini import paired_interval


def summary(records):
    for pieces, sign in [("longer", 1), ("shorter", -1)]:
        all_pairs = [x for x in records if sign * x["delta"] > 0]
        ok = [x for x in all_pairs if "scores" in x]
        for state, sub in (
            ("all", ok),
            ("source", [r for r in ok if r["state"] == "source"]),
            ("corrected", [r for r in ok if r["state"] == "corrected"]),
            ("same_query", [r for r in ok if r["start"] == r["offset"]]),
            ("one_step", [r for r in ok if sum(r["added"]) == 1]),
            (
                "same_query_corrected",
                [r for r in ok if r["start"] == r["offset"] and r["state"] == "corrected"],
            ),
        ):
            if not sub:
                continue
            groups = [r["group_id"] for r in sub]
            for channel in ["full", "first"]:
                for metric in ("intact", "far_minus_near"):

                    def vec(name, channel=channel, sub=sub, metric=metric):
                        values = [r["scores"][name][channel] for r in sub]
                        return [v[0] if metric == "intact" else v[2] - v[1] for v in values]

                    for base, method in [
                        ("native", "local"),
                        ("native", "remote"),
                        ("native", "symmetric"),
                        ("remote", "local"),
                    ]:
                        x, y = vec(base), vec(method)
                        d = [b - a for a, b in zip(x, y, strict=True)]
                        lo, hi = paired_interval(d, groups)
                        yield dict(
                            pieces=pieces,
                            overall=len(all_pairs),
                            matched=len(ok),
                            subset=state,
                            channel=channel,
                            metric=metric,
                            n=len(x),
                            groups=len(set(groups)),
                            base=base,
                            method=method,
                            before=fmean(x),
                            after=fmean(y),
                            delta=fmean(d),
                            lo=lo,
                            hi=hi,
                            up=sum(a < 0 < b for a, b in zip(x, y, strict=True)),
                            down=sum(b < 0 < a for a, b in zip(x, y, strict=True)),
                        )


def views(image, info):
    images = [image]
    for key in ("near", "far"):
        box = tuple(info[key])
        im = image.copy()
        im.paste(
            image.crop(box).filter(ImageFilter.GaussianBlur(max(1.0, 0.17 * image.height))), box
        )
        images.append(im)
    return images


@torch.inference_mode()
def run(args):
    table = []
    for name in args.models:
        context = None
        rows = []
        groups = set()
        for suite in args.suites:
            folder = args.matrix / suite / name
            probes = load_reports(folder)
            config = read(folder / "run.json")
            if context is None:
                cfg = config
                context = ContextPaddle(
                    cfg["model"]["path"],
                    device=args.device,
                    longest_edge=cfg["runtime"]["longest_edge"],
                )
            if cfg["model"] != config["model"] or cfg["runtime"] != config["runtime"]:
                raise ValueError("Incompatible runs")
            manifest = folder.parent / "manifest.jsonl"
            data = read_rows(manifest)
            current = {r["group_id"] for r in data}
            if current & groups:
                raise ValueError("Document overlap")
            groups.update(current)
            cases = [(r, contrast(r, s)) for r in data for s in r["spans"]]
            local = []
            for (row, pair), info in zip(cases, probes, strict=True):
                if row["sample_id"] != info["sample_id"] or pair[0] != info["pos"]:
                    raise ValueError("Alignment changed")
                meta, paths = matched_paths(context, pair)
                result = dict(
                    sample_id=row["sample_id"],
                    group_id=row["group_id"],
                    pos=pair[0],
                    state=info["observed"]["baseline"],
                    **meta,
                )
                if paths:
                    with Image.open(args.bench_root / row["image"]) as raw:
                        images = views(raw.convert("RGB"), info)
                    visual = context.visual(context.prepare(images, "text"))
                    scores = {}
                    for key, (choices, pivot) in paths.items():
                        full, first = paired(context, visual, choices, pivot)
                        scores[key] = dict(first=first, full=full)
                    result["scores"] = scores
                local.append(result)
            save(
                folder / "merge_control.json",
                dict(
                    manifest=digest(manifest),
                    source=digest(folder / "annotation_probe.json"),
                    rows=local,
                ),
            )
            print(name, suite, len(local), sum("scores" in r for r in local), flush=True)
            rows.extend(local)
        del context
        print(name, "atomic", sum(r["atomic"] for r in rows), "/", len(rows), flush=True)
        table.extend(dict(model=name, **entry) for entry in summary(rows))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=table[0], lineterminator="\n")
        writer.writeheader()
        for entry in table:
            writer.writerow(
                {k: round(v, 7) if isinstance(v, float) else v for k, v in entry.items()}
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("matrix", type=Path)
    p.add_argument(
        "--bench-root", type=Path, default=os.getenv("OCR_BENCH_ROOT", "data/benchmarks")
    )
    p.add_argument("--suites", nargs="+", default=["vis_check", "vis_probe"])
    p.add_argument("--models", nargs="+", default=["paddle18", "paddle16"])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    run(p.parse_args())

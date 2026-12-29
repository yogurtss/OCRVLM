#!/usr/bin/env python3
"""Disrupt the adjacent co-encoded glyph and the opposite glyph on paired synthetic lines."""

import argparse
import csv
import os
import sys
from pathlib import Path
from statistics import fmean

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ocr_mech.adapters.context_paddle import ContextPaddle
from ocr_mech.config import digest, save
from ocr_mech.data.paired_glyphs import partner_side, partner_views
from ocr_mech.data.render import local_font
from ocr_mech.data.server import read_rows
from ocr_mech.interventions.anchored import aligned_tail, split_paths
from ocr_mech.interventions.focus_replay import paired
from ocr_mech.metrics.faithful import contrast
from ocr_mech.metrics.public_mini import paired_interval


def effects(x):
    # Compare changing a common context glyph under either secret target. The
    # two opposite neighbours have equal area but different ink and identities.
    for level, o in [("clear", 0), ("weak", 3)]:
        source, alt = x[o : o + 3], x[o + 6 : o + 9]
        for metric, values in (
            ("source", source),
            ("edited", alt),
            ("bias", [(s + a) / 2 for s, a in zip(source, alt, strict=True)]),
            ("sensitivity", [(s - a) / 2 for s, a in zip(source, alt, strict=True)]),
        ):
            yield (level, metric), values


def summarize(records):
    for side in (0, 1, -1):
        sub = [x for x in records if not side or x["side"] == side]
        if not sub:
            continue
        groups = [x["group"] for x in sub]
        for channel in ("first", "full"):
            vals = [[dict(effects(x[v][channel])) for v in ("native", "split")] for x in sub]
            for key in vals[0][0]:
                raw = [(x[0][key], x[1][key]) for x in vals]
                for i, score in enumerate(["native", "split", "native_minus_split"]):
                    triplets = [
                        (a, b, [v - u for v, u in zip(a, b, strict=True)])[i] for a, b in raw
                    ]
                    original, partner, control = zip(*triplets, strict=True)
                    delta = [p - c for p, c in zip(partner, control, strict=True)]
                    lo, hi = paired_interval(delta, groups)
                    yield dict(
                        side={0: "all", 1: "right", -1: "left"}[side],
                        channel=channel,
                        read=score,
                        level=key[0],
                        metric=key[1],
                        n=len(sub),
                        groups=len(set(groups)),
                        original=fmean(original),
                        partner=fmean(partner),
                        control=fmean(control),
                        delta=fmean(delta),
                        lo=lo,
                        hi=hi,
                        positive=sum(d > 0 for d in delta),
                    )


@torch.inference_mode()
def run(args):
    font = local_font(dict(language="zh", font_size=36))
    cases = []
    groups = set()
    for path in args.manifests:
        rows = read_rows(path)
        batch = {r["group_id"] for r in rows}
        if groups & batch:
            raise ValueError("Overlapping documents")
        groups.update(batch)
        cases.extend((row, contrast(row, span)) for row in rows for span in row["spans"])
    results = []
    for model in args.models:
        ctx = ContextPaddle(os.environ["OCR_MODEL_" + model.upper()], device=args.device)
        eos = ctx.tok.eos_token_id
        records = []
        for row, pair in cases:
            d = partner_side(ctx, pair)
            if not d:
                continue
            views = partner_views(pair, font, d)
            visual = ctx.visual(ctx.prepare(views, "text"))
            a, b = ctx.encode(pair[3]), ctx.encode(pair[2])
            start, j, k, end, tail = aligned_tail(a, b, eos, 6)
            paths = [(a + [eos])[:end], b[:start] + tail]
            split, offset, _ = split_paths(ctx, a, b, start, j, k, paths)
            rec = dict(group=row["group_id"], id=row["sample_id"], pos=pair[0], side=d)
            for key, p, pos in [("native", paths, start), ("split", split, offset)]:
                full, first = paired(ctx, visual, p, pos)
                rec[key] = dict(first=first, full=full)
            records.append(rec)
        del ctx
        save(
            args.work / (model + ".json"),
            dict(
                font=digest(Path(font.path)),
                manifests=[digest(f) for f in args.manifests],
                rows=records,
            ),
        )
        print(model, len(records), flush=True)
        results.extend(dict(model=model, **entry) for entry in summarize(records))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        for r in results:
            writer.writerow({k: round(v, 7) if isinstance(v, float) else v for k, v in r.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", nargs="+", type=Path)
    parser.add_argument("--models", nargs="+", default=["paddle18", "paddle16"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--work", type=Path, default=Path("runs/word_neighbor"))
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())

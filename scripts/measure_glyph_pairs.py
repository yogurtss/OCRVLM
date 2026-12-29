#!/usr/bin/env python3
"""Measure recognition sensitivity vs string preference on pixel-matched synthetic pairs."""

import argparse
import csv
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ocr_mech.adapters.context_paddle import ContextPaddle
from ocr_mech.config import digest, read, save
from ocr_mech.data.paired_glyphs import glyph_views
from ocr_mech.data.render import local_font
from ocr_mech.data.server import read_rows
from ocr_mech.experiments.span_probe import coverage
from ocr_mech.interventions.anchored import aligned_tail, split_paths
from ocr_mech.interventions.focus_replay import paired
from ocr_mech.metrics.faithful import contrast
from ocr_mech.metrics.public_mini import paired_interval


def effects(values):
    x, xw, y, yw, blank = values
    return dict(
        blank=blank,
        bias=(x + y) / 2,
        sensitivity=(x - y) / 2,
        weak_bias=(xw + yw) / 2,
        weak_sensitivity=(xw - yw) / 2,
        source=int(x > 0),
        canonical=int(y < 0),
        both=int(x > 0 > y),
        weak_source=int(xw > 0),
        weak_canonical=int(yw < 0),
        weak_both=int(xw > 0 > yw),
    )


def add_coverage(source, records, probes):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(Path(source) / "tokenizer.json"))
    for record, (row, pair) in zip(records, probes, strict=True):
        if record["sample_id"] != row["sample_id"] or record["pos"] != pair[0]:
            raise ValueError("Wrong synthetic pair")
        a, b = (tok.encode(s, add_special_tokens=False).ids for s in pair[2:])
        pivot = next(i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y)
        left, right = (tok.decode(ids[: pivot + 1]) for ids in (a, b))
        record["extent"] = coverage(left, right, pair[0], pair[1], pair[1])


def summarize(rows):
    for kind in (
        "all",
        "longer",
        "shorter",
        "equal",
        "incomplete",
        "neither_started",
        "unequal_suffix",
        "same_extent",
        "partial",
    ):
        sub = [r for r in rows if kind in ("all", r["kind"], r["extent"])]
        if not sub:
            continue
        groups = [r["group_id"] for r in sub]
        first = [effects(r["native"]["first"]) for r in sub]
        for channel in ("first", "full"):
            native = [effects(r["native"][channel]) for r in sub]
            split = [effects(r["split"][channel]) for r in sub]
            for key in native[0]:
                a = [v[key] for v in native]
                b = [v[key] for v in split]
                delta = [y - x for x, y in zip(a, b, strict=True)]
                lo, hi = paired_interval(delta, groups)
                # Contrast stopping points paired on the same pixels and native path.
                horizon = [y - x[key] for x, y in zip(first, a, strict=True)]
                h_lo, h_hi = paired_interval(horizon, groups) if channel == "full" else ("", "")
                yield dict(
                    pieces=kind,
                    channel=channel,
                    metric=key,
                    n=len(sub),
                    groups=len(set(groups)),
                    native=sum(a) / len(a),
                    split=sum(b) / len(b),
                    delta=sum(delta) / len(delta),
                    lo=lo,
                    hi=hi,
                    increase=sum(x > 0 for x in delta),
                    decrease=sum(x < 0 for x in delta),
                    native_full_minus_first=sum(horizon) / len(horizon)
                    if channel == "full"
                    else "",
                    horizon_lo=h_lo,
                    horizon_hi=h_hi,
                )


@torch.inference_mode()
def run(args):
    font = local_font(dict(language="zh", font_size=36))
    seen = set()
    probes = []
    for f in args.manifests:
        rows = read_rows(f)
        doc = {r["group_id"] for r in rows}
        if seen & doc:
            raise ValueError("Duplicate document group across manifests")
        seen.update(doc)
        for row in rows:
            for span in row["spans"]:
                probes.append((row, contrast(row, span)))
    if not probes:
        raise ValueError("No annotated anomalies")
    results = []
    for name in args.models:
        source = os.environ["OCR_MODEL_" + name.upper()]
        if args.cached:
            data = read(args.work / (name + ".json"))
            if (
                data["font_sha256"] != digest(Path(font.path))
                or data["manifests"] != [digest(f) for f in args.manifests]
                or data["checkpoint"] != source
            ):
                raise ValueError("Stale glyph cache")
            add_coverage(source, data["rows"], probes)
            results.extend(dict(model=name, **item) for item in summarize(data["rows"]))
            continue
        ctx = ContextPaddle(source, device=args.device)
        eos = ctx.tok.eos_token_id
        records = []
        for r, pair in probes:
            views, _ = glyph_views(pair, font)
            visual = ctx.visual(ctx.prepare(views, "text"))
            a, b = ctx.encode(pair[3]), ctx.encode(pair[2])
            start, j, k, end, tail = aligned_tail(a, b, eos, 6)
            paths = [(a + [eos])[:end], b[:start] + tail]
            alt = split_paths(ctx, a, b, start, j, k, paths)
            if not alt:
                raise ValueError("Could not represent exact comparison path")
            changed, offset, lengths = alt

            def measure(choices, pos, ctx=ctx, visual=visual):
                full, first = paired(ctx, visual, choices, pos)
                return dict(full=full, first=first)

            base = measure(paths, start)
            records.append(
                dict(
                    sample_id=r["sample_id"],
                    group_id=r["group_id"],
                    pos=pair[0],
                    kind="longer" if k > j else "shorter" if k < j else "equal",
                    lengths=lengths,
                    native=base,
                    split=base if changed == paths else measure(changed, offset),
                )
            )
            if len(records) % 25 == 0:
                print(name, len(records), flush=True)
        del ctx
        save(
            args.work / (name + ".json"),
            dict(
                font_sha256=digest(Path(font.path)),
                manifests=[digest(f) for f in args.manifests],
                checkpoint=source,
                rows=records,
            ),
        )
        add_coverage(source, records, probes)
        results.extend(dict(model=name, **item) for item in summarize(records))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=results[0], lineterminator="\n")
        w.writeheader()
        for r in results:
            w.writerow({k: round(v, 7) if isinstance(v, float) else v for k, v in r.items()})
    print(args.output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifests", nargs="+", type=Path)
    p.add_argument("--models", nargs="+", choices=["paddle18", "paddle16"], default=["paddle18"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--work", type=Path, default=Path("runs/paired_glyphs"))
    p.add_argument("--cached", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())

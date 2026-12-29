#!/usr/bin/env python3
"""Run all local checks on one frozen set of candidate strings per image."""

from collections import defaultdict
from pathlib import Path

import line_study
from ocr_mech.config import digest
from ocr_mech.interventions import (
    focus_replay, glyph_calibration, line_proposals, local_agreement, nearby_ink, prefix_mass,
    span_fusion, word_check, word_views,
)
from ocr_mech.metrics import local_agreement as metrics
from ocr_mech.tracing import line_cursor


GROUPS = ("vis_dev", "lines_726", "fresh375", "recheck", "transfer", "hwdb_passage", "grid_check")
CODE = (
    focus_replay, glyph_calibration, line_proposals, local_agreement, nearby_ink,
    prefix_mass, span_fusion, word_check, word_views, line_cursor,
)


def evaluate(cfg, args, reader, group):
    font = str(args.font)
    font_sha = reader.inputs[font] = digest(args.font)
    buckets, base, observations = defaultdict(list), {}, {}

    def probe(ctx):
        if not hasattr(reader, "index"):
            reader.index = prefix_mass.SurfaceIndex(ctx.tok)
        return nearby_ink.observe(ctx, reader.index, image, font=font, **original)

    for folder, rows, records, weights in line_study.datasets(
        cfg, args, reader.model, group, reader.inputs
    ):
        n = 0
        for i, row in enumerate(rows[:args.limit]):
            key = row["sample_id"]
            image, pixels = line_study.load_image(cfg["bench_root"], row)
            original = dict(
                base=records[key]["pred"], ids=records[key]["token_ids"],
                truncated=records[key]["at_limit"],
            )
            parameters = dict(weights=weights, pixels=pixels, size=list(image.size),
                              font=font_sha, **original)
            item = reader.observe(folder.name, key, parameters, probe)
            observations[key] = item
            base[key] = records[key]
            buckets[row["source"]].append(row)
            n += len(item["proposals"])
            if not args.cached and (i % 25 == 0 or i + 1 == len(rows)):
                print(reader.model, folder.name, i + 1, "of", len(rows), n, "proposals", flush=True)
    for rows in buckets.values():
        ids = [r["sample_id"] for r in rows]
        yield from metrics.summarize(
            rows, {k: base[k] for k in ids}, {k: observations[k] for k in ids},
            legacy=cfg["models"][reader.model]["arch"] == "paddle",
        )


if __name__ == "__main__":
    cli = line_study.parser(__doc__, GROUPS)
    cli.add_argument("--font", type=Path, default=Path("/mnt/c/Windows/Fonts/msyh.ttc"))
    line_study.run(cli.parse_args(), __file__, metrics, CODE, evaluate)

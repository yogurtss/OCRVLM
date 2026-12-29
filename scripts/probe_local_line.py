#!/usr/bin/env python3
"""Test local-only, context-only and full masking on complete line manifests."""

from collections import defaultdict

import line_study
from score_public_mini import paired
from ocr_mech.config import digest, read
from ocr_mech.data.single_reader import pixel_hash
from ocr_mech.interventions import (
    border_ink, cell_grid, center_strip, line_prefilter, line_scope, local_line, ruled_paper,
    spatial_contrast,
)
from ocr_mech.metrics import local_line as metrics
from ocr_mech.tracing import line_cursor, local_sites, pixel_support, stop_probe


GROUPS = ("recheck", "grid_check", "transfer", "hwdb_passage", "followup", "cells")
CODE = (
    border_ink, cell_grid, center_strip, line_prefilter, line_scope, local_line, ruled_paper,
    spatial_contrast, line_cursor, local_sites, pixel_support, stop_probe,
)


def evaluate(cfg, args, reader, group):
    prior = "grid_line" if group in {"grid_check", "cells"} else "line_prefilter"
    expected = dict(engine="line_prefilter", min_border_ratio=0.25, rule_threshold=0.6)
    if cfg["optional_methods"]["grid_line"] != dict(expected, protect_grid=True):
        raise ValueError("Grid policy changed")
    if cfg["optional_methods"]["line_prefilter"] != expected:
        raise ValueError("Prefilter policy changed")
    limit = cfg["runtime"]["max_new_tokens"]["text"]
    buckets, maps, base, control, edits = defaultdict(list), {}, {}, {}, {}
    for folder, rows, records, weights in line_study.datasets(
        cfg, args, reader.model, group, reader.inputs
    ):
        path = folder / reader.model / (prior + ".jsonl")
        config = read(path.with_name("run.json"))["methods"][prior]
        if config != cfg["optional_methods"][prior]:
            raise ValueError("Historical line intervention differs")
        reader.inputs[str(path)] = digest(path)
        saved = paired(path, rows)
        active = 0
        for i, row in enumerate(rows):
            key = row["sample_id"]
            image, pixels = line_study.load_image(cfg["bench_root"], row)
            changed, info = local_line.views(image)
            target = saved[key]
            if prior == "line_prefilter" and info["reason"] == "grid":
                if not target["masked_input"]:
                    raise ValueError("Historical mask was not applied")
                target = dict(records[key], masked_input=False)
            if info["masked_input"] != target["masked_input"]:
                raise ValueError(f"Grid policy drift on {key}")
            if args.limit and not info["masked_input"] and i >= args.limit:
                continue
            base[key] = records[key]
            control[key] = target
            buckets[row["source"]].append(row)
            if info["masked_input"]:
                meta = dict(weights=weights, pixels=pixels, masked=pixel_hash(changed),
                            size=list(image.size), policy=info)
                edits[key] = reader.observe(
                    folder.name, key, meta,
                    lambda ctx: local_line.mix(ctx, image, changed, maps, limit, controls=True),
                )
                active += 1
                if args.limit and active == args.limit:
                    break
            if not args.cached and i % 50 == 0:
                print(reader.model, folder.name, i + 1, "of", len(rows), active, "masks", flush=True)
        print(reader.model, folder.name, active, "masks", flush=True)
    for rows in buckets.values():
        ids = [r["sample_id"] for r in rows]

        def subset(items):
            return {k: items[k] for k in ids if k in items}

        yield from metrics.summarize(rows, subset(base), subset(control), subset(edits))


if __name__ == "__main__":
    cli = line_study.parser(__doc__, GROUPS)
    line_study.run(cli.parse_args(), __file__, metrics, CODE, evaluate)

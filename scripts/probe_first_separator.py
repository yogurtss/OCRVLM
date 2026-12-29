#!/usr/bin/env python3
"""Intervene on one separator decision or its history, holding all other choices fixed."""

from pathlib import Path

import line_study
from score_public_mini import paired
from ocr_mech.config import digest, read
from ocr_mech.interventions import cell_grid, line_prefilter, spatial_contrast
from ocr_mech.metrics import first_separator as metrics
from ocr_mech.tracing import first_separator


GROUPS = ("recheck", "grid_check", "transfer", "followup")
CODE = (first_separator, line_prefilter, cell_grid, spatial_contrast)


def evaluate(cfg, args, reader, group):
    if cfg["methods"]["baseline"] != dict(alpha=0.0, reference_mode="none"):
        raise ValueError("Expected unmodified greedy baseline")
    limit = cfg["runtime"]["max_new_tokens"]["text"]
    seen = False
    for folder, rows, records, weights in line_study.datasets(
        cfg, args, reader.model, group, reader.inputs
    ):
        if not folder.name.startswith("vis_"):
            continue
        seen = True
        directory = folder / reader.model
        policy = read(directory / "run.json")["methods"]["line_prefilter"]
        if policy != cfg["optional_methods"]["line_prefilter"]:
            raise ValueError("Different prefilter settings")
        path = directory / "line_prefilter.jsonl"
        reader.inputs[str(path)] = digest(path)
        filtered = paired(path, rows)
        exposed = [r for r in rows if filtered[r["sample_id"]]["masked_input"]]
        if args.limit:
            rows = exposed = exposed[:args.limit]
        trials = {}
        protected = set()
        for i, row in enumerate(exposed):
            key = row["sample_id"]
            original, pixels = line_study.load_image(Path(cfg["bench_root"]), row)
            masked, info = line_prefilter.prepare_line(
                original, **{k: v for k, v in policy.items() if k != "engine"},
            )
            if any(filtered[key][k] != value for k, value in info.items()):
                raise ValueError("Inconsistent prefilter geometry")
            if cell_grid.detect(original):
                protected.add(key)
            params = dict(weights=weights, input=pixels, prefilter=info, policy=policy)

            def run(ctx):
                return first_separator.observe(ctx, original, masked, limit=limit)

            trials[key] = reader.observe(folder.name, key, params, run)
            if not args.cached and (i % 5 == 0 or i + 1 == len(exposed)):
                print(reader.model, folder.name, i + 1, "of", len(exposed), flush=True)
        keys = [r["sample_id"] for r in rows]
        yield from metrics.summarize(
            rows, {k: records[k] for k in keys}, {k: filtered[k] for k in keys}, trials, protected
        )
    if not seen:
        raise ValueError("No natural handwriting sheet in this group")


if __name__ == "__main__":
    parser = line_study.parser(__doc__, GROUPS)
    line_study.run(parser.parse_args(), __file__, metrics, CODE, evaluate)

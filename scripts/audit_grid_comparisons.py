#!/usr/bin/env python3
"""Compare 48 prespecified paired contrasts on direct generation in the 441-line check."""

import argparse
from pathlib import Path

from evidence_ctc import load_control
from score_dataset_metrics import ROOT, matrix_data
from ocr_mech.config import digest, read, save
from ocr_mech.metrics import paired_blocks
from ocr_mech.report.evidence_tables import MODELS, write_table


PAIRS = [
    ("line_prefilter", "grid_line"),
    ("line_prefilter", "spanning_line"),
    ("baseline", "spanning_line"),
    ("cover_lines", "spanning_line"),
    ("baseline", "spanning_fields"),
    ("cover_lines", "spanning_fields"),
    ("ctc_only", "spanning_fields"),
    ("spanning_line", "spanning_fields"),
]


def comparisons(matrix, bench, inputs):
    lock = ROOT / "configs/datasets/grid_check.lock.json"
    inputs[str(lock)] = digest(lock)
    expected = read(lock)["manifests"]
    for suite, n, groups in (("hwdb_grid", 345, 115), ("vis_grid", 96, 96)):
        path = matrix / suite
        if digest(path / "manifest.jsonl") != expected[suite]:
            raise ValueError(f"Missing locked sample in {suite}")
        control = load_control(path, inputs)
        if not control or len(control) != n:
            raise ValueError(f"Incomplete PP6 control in {suite}")
        for model in MODELS:
            result = matrix_data(matrix, model, [suite], bench, inputs)
            if not result:
                raise ValueError(f"Missing model {model} in {suite}")
            rows, methods = result
            methods["ctc_only"] = control
            for ref, name in PAIRS:
                if ref not in methods or name not in methods:
                    raise ValueError(f"Incomplete direct generation for {suite} {model}")
                r = paired_blocks.block_gain(rows, methods[ref], methods[name])
                if (r["n"], r["groups"]) != (n, groups):
                    raise ValueError(f"Invalid groups in {suite}")
                yield dict(suite=suite, model=model, reference=ref, method=name, **r)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--bench", type=Path, default=ROOT / "data/benchmarks")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs = {f: digest(f) for f in (__file__, paired_blocks.__file__)}
    rows = list(comparisons(args.matrix, args.bench, inputs))
    if len({tuple(r[k] for k in ("suite", "model", "reference", "method")) for r in rows}) != 48:
        raise ValueError("Expected exactly 48 unique comparisons")
    adjusted = paired_blocks.holm([r["probability"] for r in rows])
    for row, value in zip(rows, adjusted, strict=True):
        p = row.pop("probability")
        row.update(p_exact=str(p), p=float(p), p_holm=float(value))
    write_table(rows, args.output)
    save(args.output.with_suffix(".json"), dict(inputs=inputs, output=digest(args.output)))


if __name__ == "__main__":
    main()

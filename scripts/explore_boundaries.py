#!/usr/bin/env python3
"""Build a private, offline index of real crops and teacher-free decoding experiments."""

import argparse
from dataclasses import asdict
from pathlib import Path

from ocr_mech.config import digest, read
from ocr_mech.data.natural_edges import SPLITS, eligible
from ocr_mech.report.boundary_cases import pack, publish, verify
from ocr_mech.report.evidence_tables import MODELS, read_csv


def main(args):
    folder = args.root / "decisions"
    csv = folder / "effects.csv"
    spec = read(csv.with_suffix(".inputs.json"))
    if spec["output_sha256"] != digest(csv):
        raise ValueError("Inconsistent benchmark results")
    table = list(read_csv([csv]))
    data = {}
    for suite in SPLITS:
        _, rows = eligible(suite, args.bench, args.root / "alignment", args.locks)
        cases = []
        for row, mask, registration in rows:
            key = row["sample_id"]
            if Path(key).name != key:
                raise ValueError("Invalid ID")
            predictions = {}
            for model in MODELS:
                path = folder / suite / model / (key + ".json")
                if digest(path) != spec["inputs"][str(path)]:
                    raise ValueError("Mismatched trace")
                saved = read(path)
                info = saved["protocol"]
                identity = key, suite, row["pixel_sha256"], asdict(mask), registration
                if tuple(info[k] for k in ("sample", "suite", "pixels", "mask", "registration")) != (
                    identity
                ):
                    raise ValueError("Inconsistent geometry or image")
                predictions[model] = saved["item"]["readings"]
            cases.append(pack(args.bench, args.output, row, mask, predictions))
        verify(cases, table, suite)
        data[suite] = cases
    publish(data, Path(__file__).with_suffix(".html"), args.output)
    print(sum(map(len, data.values())), "local cases")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/evidence"))
    parser.add_argument("--bench", type=Path, default=Path("data/benchmarks"))
    parser.add_argument("--locks", type=Path, default=Path("configs/datasets"))
    parser.add_argument("--output", type=Path, default=Path("runs/evidence/boundary-cases.html"))
    main(parser.parse_args())

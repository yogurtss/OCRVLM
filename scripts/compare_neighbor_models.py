"""Match the same adjacent pixels across two frozen models with different tokenizers."""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from probe_handwriting_neighbor import effects

from ocr_mech.config import digest, read
from ocr_mech.metrics.public_mini import paired_interval


def cases(matrix, suites, a, b):
    seen = set()
    for suite in suites:
        folder = matrix / suite
        manifest = digest(folder / "manifest.jsonl")

        def observations(key, root=folder, expected=manifest):
            path = root / key
            state = read(path / "handwriting_neighbor.json")
            if state["manifest"] != expected or state["baseline"] != digest(
                path / "baseline.jsonl"
            ):
                raise ValueError("Unmatched image or baseline")
            return state["rows"]

        for x, y in zip(observations(a), observations(b), strict=True):
            name = x["sample_id"], x["pos"], x["group_id"]
            if name in seen or name != (y["sample_id"], y["pos"], y["group_id"]):
                raise ValueError("Unpaired or repeated character")
            seen.add(name)
            yield x, y


def compare(samples):
    """Positive direction means removing the shared right neighbor helps the single side."""
    kinds = ("right", "reverse_right")
    group = Counter((a["kind"], b["kind"]) for a, b in samples)
    print(group, flush=True)
    switched = [
        (i, x, y)
        for a, b in samples
        for i, x, y in [(0, a, b), (1, b, a)]
        if x["kind"] in kinds and y["kind"] == "single"
    ]
    for key in ("all", "first_model_merged", "second_model_merged", "right", "reverse_right"):
        pairs = [
            (x, y)
            for i, x, y in switched
            if key in ("all", x["kind"], ("first_model_merged", "second_model_merged")[i])
        ]
        valid = [(x, y) for x, y in pairs if x.get("boxes") and y.get("boxes")]
        if any(x["boxes"] != y["boxes"] for x, y in valid):
            raise ValueError("Compared different blur windows")
        groups = [x["group_id"] for x, y in valid]
        indices = [(1 if x["kind"] == "right" else -1, x, y) for x, y in valid]
        for encoding, stop in [("native", "first"), ("split", "first"), ("native", "full")]:
            row = dict(
                partition=key,
                total=len(pairs),
                n=len(valid),
                groups=len(set(groups)),
                encoding=encoding,
                stop=stop,
            )
            if valid:

                def measure(item, path=encoding, stage=stop):
                    return effects(item[path], stage, "right_minus_left")

                left = [s * measure(x) for s, x, y in indices]
                right = [s * measure(y) for s, x, y in indices]
                delta = [x - y for x, y in zip(left, right, strict=True)]
                lo, hi = paired_interval(delta, groups)
                row.update(
                    merged=fmean(left),
                    single=fmean(right),
                    delta=fmean(delta),
                    lo=lo,
                    hi=hi,
                    positive=sum(x > 0 for x in delta),
                )
            yield row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("matrix", type=Path)
    p.add_argument("--models", nargs=2, default=["paddle18", "ovis"])
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    data = []
    for names in [["vis_check", "vis_probe"], ["vis_sibling"]]:
        pairs = list(cases(args.matrix, names, *args.models))
        data.extend(
            dict(
                first_model=args.models[0],
                second_model=args.models[1],
                suites="+".join(names),
                **item,
            )
            for item in compare(pairs)
        )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in data for k in row)), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(data)

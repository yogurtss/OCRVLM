"""Probe local and displaced image evidence on a completed VisCGEC comparison."""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from PIL import Image
from score_public_mini import paired

from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.experiments.line_probe import probe
from ocr_mech.metrics.public_mini import measures, paired_interval


def report(rows):
    for reader in ("ctc", "vlm"):
        for key in ("all", "accepted", "rejected", "rescued", "harmful"):
            batch = [r for r in rows if (key == "all" or r[key]) and None not in r[reader]]
            if not batch:
                continue
            base, near, far = np.array([r[reader] for r in batch]).T
            groups = [r["group_id"] for r in batch]
            diff = far - near
            ci = paired_interval(diff, groups)
            print(
                reader,
                key,
                len(batch),
                "means",
                *(round(x.mean(), 3) for x in [base, near, far, diff]),
                "CI",
                *[round(q, 3) for q in ci],
                "positive",
                int((diff > 0).sum()),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument(
        "--bench-root", default=os.getenv("OCR_BENCH_ROOT", "data/benchmarks"), type=Path
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--match-ink", action="store_true")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    context = None
    current = None
    for folder in args.folders:
        dst = folder / ("line_probe_ink.json" if args.match_ink else "line_probe.json")
        print(folder, flush=True)
        if args.report:
            report(read(dst)["rows"])
            continue
        config = read(folder / "run.json")
        path = folder.parent / "manifest.jsonl"
        if digest(path) != config["manifest_sha256"]:
            raise ValueError("Manifest mismatch")
        rows = read_rows(path)
        base = paired(folder / "baseline.jsonl", rows)
        records = paired(folder / "line_evidence.jsonl", rows)
        from ocr_mech.adapters.context_paddle import ContextPaddle
        from ocr_mech.adapters.ctc import LineCTC

        params = config["methods"]["line_evidence"]
        key = (config["model"]["path"], params["root"], config["runtime"]["longest_edge"])
        if context is None or key != current:
            context = None
            context = ContextPaddle(key[0], device=args.device, longest_edge=key[2])
            ctc = LineCTC(key[1], args.device)
            current = key
        items = []
        for r in rows:
            sid = r["sample_id"]
            rec = records[sid]
            if not rec["edits"]:
                continue
            initial = base[sid]["pred"]
            with Image.open(args.bench_root / r["image"]) as image:
                effects = probe(
                    context,
                    ctc,
                    image.convert("RGB"),
                    initial,
                    rec,
                    params["horizon"],
                    match_ink=args.match_ink,
                )
            for e in effects:
                gain = (
                    measures("text", r["gt"], initial)["CER"]
                    - measures("text", r["gt"], e["pred"])["CER"]
                )
                items.append(
                    dict(
                        sample_id=sid,
                        group_id=r["group_id"],
                        **e,
                        rejected=not e["accepted"],
                        rescued=e["accepted"] and gain > 0,
                        harmful=e["accepted"] and gain < 0,
                    )
                )
        save(
            dst,
            dict(
                rows=items,
                manifest=digest(path),
                predictions=digest(folder / "line_evidence.jsonl"),
                total=sum(len(x["edits"]) for x in records.values()),
            ),
        )
        report(items)


if __name__ == "__main__":
    main()

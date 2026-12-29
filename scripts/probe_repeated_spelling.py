#!/usr/bin/env python3
"""Read the same paragraph with two word positions crossed, including the unmodified image."""

from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
import gc
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image
import torch

import benchmark_checked_mini as bench
import compare_text_readers as controls
from probe_spaced_blocks import memo
from run_hncd_config import load_config
from ocr_mech.config import digest, read, save
from ocr_mech.metrics import repeated_spelling as scoring
from ocr_mech.report.evidence_tables import MODELS, write_table


LOCK = Path("configs/datasets/repeated_spelling.lock.json")
PIN = "dc4bd9176d944e033a1439cc12a4b0055834abb222ddffb5e3befefc03e7c1d8"


def seam(pixels, positions, size):
    """Largest single-channel darkness on *both* sides of any cut in a new or original crop."""
    z = 255 - pixels.min(axis=2)
    w, h = size
    peak = 0
    for x, y in positions:
        frame = z[y-1:y+h+1, x-1:x+w+1]
        for plane in (frame, frame.T):
            top = np.minimum(plane[0, 1:-1], plane[1, 1:-1]).max()
            bottom = np.minimum(plane[-1, 1:-1], plane[-2, 1:-1]).max()
            peak = max(peak, int(top), int(bottom))
    return peak


def crossed(image, positions, size, original):
    """No interpolation. Use the exact two arrays already present in the input."""
    base = np.asarray(image.convert("RGB"))
    w, h = size
    if (len(positions) != 2 or original not in scoring.MIXED or w < 1 or h < 1 or
            any(x < 1 or y < 1 or x+w >= image.width or y+h >= image.height for x, y in positions)):
        raise ValueError("Expected two interior fields")
    (x, y), (u, v) = positions
    if not (y+h <= v or (y == v and x+w <= u)):
        raise ValueError("Fields must be disjoint in reading order")
    patches = {k: base[j:j+h, i:i+w] for k, (i, j) in zip(original, positions, strict=True)}
    n = int((patches["O"] != patches["X"]).any(2).sum())
    if n == 0 or any(p.min() >= 128 for p in patches.values()):
        raise ValueError("Expected two different, nonempty word fields")
    for case in scoring.CASES:
        result = base.copy()
        for letter, (i, j) in zip(case, positions, strict=True):
            result[j:j+h, i:i+w] = patches[letter]
        count = int((result != base).any(2).sum())
        peak = seam(result, positions, size)
        if count != n * sum(a != b for a, b in zip(case, original, strict=True)) or peak > 64:
            raise ValueError(f"Overlapping ink, missing change or unexpected edit ({peak})")
        yield case, Image.fromarray(result), peak, count


def keep(image, directory, cached):
    """The reader sees content-addressed PNGs without any word or coordinate metadata."""
    key = sha256(image.tobytes()).hexdigest()
    path = directory / f"{key}.png"
    if not path.exists() and not cached:
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path)
    with Image.open(path) as source:
        if (source.mode, source.size, source.tobytes()) != ("RGB", image.size, image.tobytes()):
            raise ValueError("Different pixels on disk")
    return path


def roster(root, output, cached, inputs):
    if digest(LOCK) != PIN:
        raise ValueError("Unexpected word positions")
    inputs[str(LOCK)] = PIN
    cfg = read(LOCK)
    pool = {}
    for source, entry in cfg["inputs"].items():
        path = root / entry["path"]
        inputs[str(path)] = digest(path)
        if inputs[str(path)] != entry["digest"]:
            raise ValueError("Different source manifest")
        for row in bench.direct.read_rows(path):
            if row["source"] == "chaos_bench_block":
                if row["sample_id"] in pool:
                    raise ValueError("Duplicate paragraph")
                pool[row["sample_id"]] = (source, row)
    out = []
    for key, note in cfg["records"].items():
        source, row = pool[key]
        path = root / row["image"]
        inputs[str(path)] = digest(path)
        if note["source"] != source or inputs[str(path)] != note["sha256"]:
            raise ValueError("Changed paragraph")
        span = row["spans"][note["index"]]
        x, y = note["positions"][note["original"].index("X")]
        w, h = note["size"]
        a, b, c, d = span["bbox_crop"]
        if not (x <= (a+c)/2 < x+w and y <= (b+d)/2 < y+h):
            raise ValueError("Marked spelling outside its source field")
        sample = dict(page=row["group_id"], key=key, span=span, **note)
        scoring.validate(sample)
        with Image.open(path) as im:
            batch = crossed(im, note["positions"], note["size"], note["original"])
            paths, seams, changes = {}, {}, {}
            for case, image, peak, changed in batch:
                target = paths[case] = keep(image, output / "crops", cached)
                inputs[str(target)] = digest(target)
                seams[case], changes[case] = peak, changed
        out.append(dict(sample, paths=paths, peak=max(seams.values()), edits=changes))
    if (len(pool) != 399 or len(out) != 30 or len({r["page"] for r in out}) != 30 or
            len({p for r in out for p in r["paths"].values()}) != 120):
        raise ValueError("Expected 120 distinct crops from 30 distinct pages")
    return out


def decode(reader, path):
    """No annotations, original text or paired image are available during generation."""
    main = reader.read(path)
    if (main["method"], main["scope"]) != ("checked", "paragraph"):
        raise ValueError("Wrong reader")
    # Keep the PP6-only reads separate from the choices made by the VLM.
    strips = controls.observe(reader.decoder.line_ctc, "paragraph", path)
    variants = controls.controls(reader.decoder.context, main["original"], strips, reader.limit)
    return dict(original=main["original"], spaced=main["strict"], checked=main["pred"], **variants)


@torch.inference_mode()
def infer(args, cfg, model, samples, inputs):
    folder = args.output / model
    settings = dict(reader=bench.direct.protocol(cfg, model, args.device), scripts=bench.provenance(),
                    driver=digest(__file__), control=digest(controls.__file__), positions=PIN)
    receipt = folder / "settings.json"
    if not receipt.exists() and not args.cached:
        save(receipt, settings)
    if read(receipt) != settings:
        raise ValueError("Different reader, model weights or runtime")
    inputs[str(receipt)] = stamp = digest(receipt)
    reader, results = None, {}
    paths = [p for row in samples for p in row["paths"].values()]
    for i, path in enumerate(sorted(paths), 1):
        output = folder / (path.stem + ".json")
        meta = dict(settings=stamp, pp6=controls.printed.protocol(args, path), image=digest(path))
        if meta["image"] != inputs[str(path)]:
            raise ValueError("Image changed before inference")
        if reader is None and not output.exists() and not args.cached:
            reader = bench.app.CheckedReader(deepcopy(cfg), model, "paragraph", args.device)
        results[path] = memo(output, meta, lambda: decode(reader, path), args, inputs)
        if i % 10 == 0 or i == len(paths):
            print(model, i, "of", len(paths), flush=True)
    return {s["key"]: {k: results[p] for k, p in s["paths"].items()} for s in samples}


def run(args):
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    files = {str(f): digest(f) for f in (args.config, __file__, scoring.__file__)}
    samples = roster(Path(cfg["bench_root"]), args.output, args.cached, files)
    design = [{**s, "paths": {k: str(v) for k, v in s["paths"].items()}} for s in samples]
    roster_file = args.output / "design.json"
    if not args.cached and not roster_file.exists():
        save(roster_file, design)
    if read(roster_file) != design:
        raise ValueError("Different crop design")
    files[str(roster_file)] = digest(roster_file)
    print("pairs", len(samples), "clean edges", sum(s["peak"] == 0 for s in samples),
          "single pair", sum(s["count"] == 1 for s in samples),
          Counter(s["original"] for s in samples), flush=True)
    if args.plan:
        return
    scores, tests = [], []
    auxiliary = None
    for model in MODELS:
        data = infer(args, cfg, model, samples, files)
        check = {key: {k: [v["pp6_lines"], v["pp6_votes"]] for k, v in cases.items()}
                 for key, cases in data.items()}
        if auxiliary is not None and auxiliary != check:
            raise ValueError("Inconsistent PP6 controls")
        auxiliary = check
        summary, comparisons = scoring.summarize(model, samples, data)
        scores.extend(summary)
        tests.extend(comparisons)
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    tables = {}
    for name, rows in (("scores", scores), ("tests", scoring.adjust(tests, MODELS))):
        path = args.output / (name + ".csv")
        print(write_table(rows, path), path)
        tables[name] = digest(path)
    save(args.output / "inputs.json", dict(inputs=files, tables=tables))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/repeated-spelling"))
    cli.add_argument("--cached", action="store_true")
    cli.add_argument("--plan", action="store_true")
    run(cli.parse_args())

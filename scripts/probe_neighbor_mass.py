"""Repeat character-cover controls on real, manually paired handwriting. Diagnostics only."""

import argparse
import os
import sys
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch
from compare_span_rules import write_results
from PIL import Image

from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.experiments.merge_probe import blurred_triple
from ocr_mech.interventions.anchored import aligned_tail
from ocr_mech.interventions.prefix_mass import SurfaceIndex, common_length, event, likelihoods
from ocr_mech.metrics.faithful import contrast
from ocr_mech.metrics.public_mini import paired_interval


def compare(ctx, index, pair, images):
    i, j, a, b = pair
    paths = [ctx.encode(s) for s in (a, b)]
    pos, stop_a, stop_b, _, _ = aligned_tail(*paths, index.eos, 6)
    prefix = tuple(paths[0][:pos])
    two = True
    reqs = {}
    for k, (text, path, end) in enumerate(zip([a, b], paths, [stop_a, stop_b], strict=True)):
        f = path[pos:end]
        if not f:
            raise ValueError("Expected two distinct nonempty paths")
        two = two and ctx.tok.decode(path[:end], skip_special_tokens=True) == text[: i + 2]
        reqs["first", k] = (prefix, [((), (f[0],))])
        reqs["joint", k] = (prefix, [(tuple(f[:-1]), (f[-1],))])
        for rule, boundary in [("mass_x", j), ("mass_xy", j + 1)]:
            q = event(index, prefix, text, boundary)
            if not q:
                return
            reqs[rule, k] = q
    scores = likelihoods(ctx, ctx.visual(ctx.prepare(images, "text")), reqs)
    out = {rule: (scores[rule, 0] - scores[rule, 1]).tolist() for rule, k in reqs if k == 0}
    return dict(
        scores=out,
        exact_two=two
        and common_length(a, b) == len(ctx.tok.decode(prefix, skip_special_tokens=True)),
    )


def summarize(records):
    for kind in ("right", "single", "reverse_right"):
        all_records = [r for r in records if r["kind"] == kind]
        for subset in ("all", "exact_two"):
            eligible = [
                r for r in all_records if r.get("scores") and (subset == "all" or r["exact_two"])
            ]
            if not eligible:
                continue
            groups = [r["group_id"] for r in eligible]
            for measure, control in [
                ("first", None),
                ("joint", None),
                ("full", None),
                ("mass_x", None),
                ("mass_xy", None),
                ("joint", "first"),
                ("full", "joint"),
                ("mass_x", "first"),
                ("mass_xy", "joint"),
            ]:
                gaps = []
                targets = []
                clean = []
                for record in eligible:
                    values = record["scores"]
                    raw, left, near, right = [
                        a - b
                        for a, b in zip(values[measure], values.get(control, [0] * 4), strict=True)
                    ]
                    gaps.append(right - left)
                    targets.append(raw - near)
                    clean.append(raw)
                lo, hi = paired_interval(gaps, groups)
                yield dict(
                    kind=kind,
                    total=len(all_records),
                    subset=subset,
                    n=len(eligible),
                    groups=len(set(groups)),
                    measure=measure + "_minus_" + control if control else measure,
                    avg=fmean(gaps),
                    lo=lo,
                    hi=hi,
                    positive=sum(z > 0 for z in gaps),
                    negative=sum(z < 0 for z in gaps),
                    absolute=fmean(map(abs, gaps)),
                    clear_minus_target=fmean(targets),
                    clear_positive=sum(v > 0 for v in clean),
                )


@torch.inference_mode()
def run(args):
    results = []
    for name in args.models:
        ctx = idx = None
        for suites in (["vis_check", "vis_probe"], ["vis_sibling"]):
            records = []
            for suite in suites:
                folder = args.matrix / suite / name
                cfg = read(folder / "run.json")
                src = folder / "handwriting_neighbor.json"
                prior = read(src)
                manifest = folder.parent / "manifest.jsonl"
                if (
                    prior["manifest"] != digest(manifest)
                    or cfg["manifest_sha256"] != prior["manifest"]
                ):
                    raise ValueError("Stale natural images")
                path = folder / "neighbor_mass.json"
                key = dict(
                    prior=digest(src),
                    implementation=digest(ROOT / "src/ocr_mech/interventions/prefix_mass.py"),
                )
                if args.cached:
                    cache = read(path)
                    if key != cache["identity"]:
                        raise ValueError("Stale probes")
                    records.extend(cache["rows"])
                    continue
                if ctx is None:
                    ctx = line_context(cfg["model"], cfg["runtime"], args.device)
                    idx = SurfaceIndex(ctx.tok)
                entries = []
                batch = read_rows(manifest)
                pairs = [(row, contrast(row, s)) for row in batch for s in row["spans"]]
                for (r, pair), q in zip(pairs, prior["rows"], strict=True):
                    if q["sample_id"] != r["sample_id"] or q["pos"] != pair[0]:
                        raise ValueError("Unmatched position")
                    if q["kind"] not in ("right", "reverse_right", "single"):
                        continue
                    entry = dict(
                        group_id=r["group_id"],
                        kind=q["kind"],
                        sample_id=q["sample_id"],
                        pos=q["pos"],
                    )
                    entries.append(entry)
                    if not q.get("boxes"):
                        continue
                    with Image.open(args.bench_root / r["image"]) as im:
                        images = blurred_triple(im.convert("RGB"), q["boxes"])
                    values = compare(ctx, idx, pair, images)
                    if values:
                        entry.update(values)
                        before = q["native"]["real"]
                        entry["scores"]["full"] = before["full"]
                        entry["max_difference"] = max(
                            abs(x - y)
                            for x, y in zip(before["first"], entry["scores"]["first"], strict=True)
                        )
                print(
                    name,
                    suite,
                    len(entries),
                    "max first difference",
                    max(r.get("max_difference", 0) for r in entries),
                    flush=True,
                )
                save(path, dict(identity=key, rows=entries))
                records.extend(entries)
            results.extend(
                dict(model=name, suites="+".join(suites), **row) for row in summarize(records)
            )
        del ctx, idx
    write_results(args.output, results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("matrix", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--models", nargs="+", default=["paddle18", "paddle16", "ovis"])
    p.add_argument(
        "--bench-root", type=Path, default=os.getenv("OCR_BENCH_ROOT", "data/benchmarks")
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--cached", action="store_true")
    run(p.parse_args())

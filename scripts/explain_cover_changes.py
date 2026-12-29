"""Inspect only decisions that differ between the single native path and all character covers.

Recompute the identical batch of histories. Split the probability into the
native completion, other possible crossing tokens after its exact history,
and different earlier tokenizations. All examples are outcome-selected.
"""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from compare_span_rules import PREVIOUS, write_results
from PIL import Image
from score_public_mini import paired

from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, read
from ocr_mech.data.server import read_rows
from ocr_mech.interventions.cover_fusion import prepare
from ocr_mech.interventions.prefix_mass import SurfaceIndex, likelihoods
from ocr_mech.interventions.span_fusion import lattice
from ocr_mech.metrics.behavior import distance
from ocr_mech.metrics.public_mini import compact


def breakdown(ctx, idx, image, base, record, budget):
    texts = lattice(base, record["line_read"], record["regions"])
    paths = [ctx.encode(s) for s in texts]
    edges, requests = prepare(idx, paths, texts, record, budget)
    for n, e in enumerate(edges):
        for k in (e["a"], e["b"]):
            if (n, "native", k) not in requests:
                continue
            prefix, terms = requests[n, "sum", k]
            native = requests[n, "native", k][1][0][0]
            # All completions with the canonical earlier history. Adding this
            # extra reduction never changes the batch of histories passed to the LM.
            requests[n, "crossing", k] = (prefix, [(h, t) for h, t in terms if h == native])
    raw = likelihoods(ctx, ctx.visual(ctx.prepare([image], "text")), requests)
    values = {k: x.item() for k, x in raw.items()}
    for n, (e, trace) in enumerate(zip(edges, record["cover_edges"], strict=True)):
        if any(e[k] != trace[k] for k in ("a", "b", "position", "full", "ctc")):
            raise ValueError("Replayed edge differs")
        if "native" not in trace:
            continue
        for key in ("native", "crossing", "sum"):
            e[key] = values[n, key, e["b"]] - values[n, key, e["a"]]
            if key in trace and abs(e[key] - trace[key]) > 1e-5:
                raise ValueError(f"Changed likelihood for {key}")
        for k, label in ((e["a"], "base"), (e["b"], "alternative")):
            first = values[n, "native", k]
            mid = values[n, "crossing", k]
            last = values[n, "sum", k]
            if mid + 1e-5 < first or last + 1e-5 < mid:
                raise ValueError("Probability decomposition mismatch")
            e[label + "_last_tokens"] = mid - first
            e[label + "_other_histories"] = last - mid
    for i in range(len(record["regions"])):
        bit = 1 << i
        if not (record["native_cover"] ^ record["selected"]) & bit:
            continue
        key = "native" if record["selected"] & bit else "sum"
        sub = [r for r in edges if r["position"] == i]
        edge = min(sub, key=lambda e, k=key: e["ctc"] + e.get(k, e["full"]))
        yield dict(
            edge,
            accepted=bool(record["selected"] & bit),
            min_native=min(r["ctc"] + r.get("native", r["full"]) for r in sub),
            min_sum=min(r["ctc"] + r.get("sum", r["full"]) for r in sub),
        )


@torch.inference_mode()
def run(args):
    results = []
    for model in args.models:
        ctx = idx = None
        for suite in [*PREVIOUS, "vis_extent", "hwdb_extent", "vis_cover"]:
            folder = args.matrix / suite / model
            cfg = read(folder / "run.json")
            manifest = folder.parent / "manifest.jsonl"
            if digest(manifest) != cfg["manifest_sha256"]:
                raise ValueError("Stale manifest")
            rows = read_rows(manifest)
            base = paired(folder / "baseline.jsonl", rows)
            full = paired(folder / "cover_lines.jsonl", rows)
            for r in rows:
                k = r["sample_id"]
                rec = full[k]
                native = rec.get("native_cover", 0)
                if native == rec.get("selected", 0):
                    continue
                if ctx is None:
                    model_spec = cfg["model"], cfg["runtime"]
                    ctx = line_context(*model_spec, args.device)
                    idx = SurfaceIndex(ctx.tok)
                if model_spec != (cfg["model"], cfg["runtime"]):
                    raise ValueError("Changed inference model")
                a = base[k]["pred"]
                variants = lattice(a, rec["line_read"], rec["regions"])
                with Image.open(args.bench_root / r["image"]) as im:
                    diagnostics = list(
                        breakdown(
                            ctx,
                            idx,
                            im.convert("RGB"),
                            a,
                            rec,
                            cfg["methods"]["cover_lines"]["cover_budget"],
                        )
                    )
                gt = compact(r["gt"])
                for item in diagnostics:
                    results.append(
                        dict(
                            model=model,
                            suite=suite,
                            sample_id=k,
                            line_edit_delta=distance(gt, compact(rec["pred"]))
                            - distance(gt, compact(variants[native])),
                            **item,
                        )
                    )
            print(model, suite, len(results), flush=True)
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
    run(p.parse_args())

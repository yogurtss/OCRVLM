#!/usr/bin/env python3
"""Cross blank space and token segmentation at CTC-proposed Han disagreements."""

import argparse
import gc
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from PIL import Image
import torch

from probe_han_evidence import DEFAULT_MODELS, SETS, records
from run_hncd_config import load_config
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, read, save
from ocr_mech.data.single_reader import pixel_hash
from ocr_mech.interventions import han_gaps, han_evidence, word_check, word_views
from ocr_mech.metrics.dataset_scores import line_counts, matrix_pair
from ocr_mech.metrics.evidence import measure
from ocr_mech.report.evidence_tables import write_table


def scores_for_row(item, idx, base, other, truth):
    """Labels enter this diagnostic only after replacements have been decided."""
    alt = base[:idx] + other[idx] + base[idx + 1 :]
    gain = line_counts(truth, base)[2] - line_counts(truth, alt)[2]
    stats = {}
    for path, values in item["scores"].items():
        outer, inner, hidden_outer, hidden_inner = values["full"]
        stats.update(
            {
                path + "_outer": outer,
                path + "_inner": inner,
                path + "_visible_outer": outer - hidden_outer,
                path + "_visible_inner": inner - hidden_inner,
                path + "_drift": values["drift"],
            }
        )
    return gain, stats


def evaluate(cfg, args, inputs, diagnostics):
    bench = Path(cfg["bench_root"])
    parent = read(args.traces / "inputs.json")
    inputs[str(args.traces / "inputs.json")] = digest(args.traces / "inputs.json")
    spec = dict(
        seed=cfg["seed"],
        runtime=cfg["runtime"],
        device=args.device,
        implementation=[
            digest(m.__file__) for m in (han_gaps, han_evidence, word_check, word_views)
        ],
    )
    for model in args.models:
        ctx = None
        for group in args.groups:
            suites = records(cfg, args.root, group, model, inputs)
            for suite, rows, current, ctc in suites:
                results = {k: {} for k in han_gaps.METHODS}
                stats = defaultdict(list)
                eligible = seen = n = 0
                for r in rows:
                    key = r["sample_id"]
                    base, other = current[key]["pred"], ctc[key]["pred"]
                    trials = []
                    if han_evidence.disputes(base, other):
                        eligible += 1
                        origin = args.traces / suite / model / (key + ".json")
                        sha = digest(origin)
                        if sha != parent[str(origin)]:
                            raise ValueError("Changed prior disputes")
                        inputs[str(origin)] = sha
                        old = read(origin)
                        check = dict(
                            id=key,
                            base=base,
                            ctc_text=other,
                            image=r["pixel_sha256"],
                            model=cfg["models"][model],
                            runtime=cfg["runtime"],
                        )
                        if any(old["protocol"][k] != v for k, v in check.items()):
                            raise ValueError("Stale probe input")
                        seen += len(old["item"]["probes"])
                        path = args.output / suite / model / (key + ".json")
                        conditions = dict(spec, model=cfg["models"][model], id=key, parent=sha)
                        if not args.cached and not path.exists():
                            if ctx is None:
                                ctx = line_context(
                                    cfg["models"][model], cfg["runtime"], args.device
                                )
                                if any(p.requires_grad for p in ctx.model.parameters()):
                                    raise ValueError("Non-frozen model")
                            with Image.open(bench / r["image"]) as im:
                                if pixel_hash(im) != r["pixel_sha256"]:
                                    raise ValueError("Changed source image")
                                tests = han_gaps.check(ctx, im, base, other, old["item"])
                            save(path, dict(protocol=conditions, probes=tests))
                        item = read(path)
                        if item["protocol"] != conditions:
                            raise ValueError("Stale spacing trace")
                        trials = item["probes"]
                        inputs[str(path)] = digest(path)
                        if eligible % 40 == 1:
                            print(model, suite, eligible, flush=True)
                    for k, text in han_gaps.apply(base, other, trials).items():
                        results[k][key] = dict(pred=text)
                    for item in trials:
                        n += 1
                        gain, values = scores_for_row(item, item["index"], base, other, r["gt"])
                        stats[gain].append(values)
                fields = dict(group=group, model=model, suite=suite)
                for gain, subset in sorted(stats.items()):
                    values = {
                        k: (max if k.endswith("_drift") else fmean)(d[k] for d in subset)
                        for k in subset[0]
                    }
                    diagnostics.append(dict(**fields, gain=gain, disputes=len(subset), **values))
                methods = dict(clipped_both=current, **results)
                comparisons = [("clipped_both", key, True) for key in methods]
                for row in measure(rows, methods, matrix_pair, comparisons):
                    yield dict(**fields, eligible=eligible, seen=seen, probes=n, **row)
        del ctx
        gc.collect()
        if args.device.startswith("cuda") and not args.cached:
            torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--root", type=Path, default=Path("runs/evidence"))
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    p.add_argument("--groups", nargs="+", choices=SETS, required=True)
    p.add_argument("--traces", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cached", action="store_true")
    args = p.parse_args()
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    inputs = {"driver": digest(__file__)}
    details = []
    print(
        write_table(evaluate(cfg, args, inputs, details), args.output / "effects.csv"), "outcomes"
    )
    if details:
        write_table(details, args.output / "diagnostics.csv")
    save(args.output / "inputs.json", inputs)

#!/usr/bin/env python3
"""Trace errors made by five translated formula views back to the individual reads."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from score_dataset_metrics import matrix_data
from ocr_mech.config import digest, save
from ocr_mech.interventions.formula_phase import PLACES, summarize
from ocr_mech.metrics.dataset_scores import hme_hit
from ocr_mech.report.evidence_tables import MODELS, write_table


def outcome(row, baseline, pooled):
    """Use all five independent greedy strings before consensus and validity filters."""
    base = baseline["pred"]
    stage = pooled["phase"]
    if stage.get("skipped") or any(stage["views"][v]["truncated"] for v in PLACES):
        raise ValueError("This diagnostic requires five complete translations")
    text = pooled["pred"]
    if summarize(base, stage)["pooled"] != text:
        raise ValueError("Pooled reading did not reproduce")
    raw = [stage["views"][v]["pred"] for v in PLACES]
    hits = [hme_hit(row, s) for s in raw]
    ok, new = hme_hit(row, base), hme_hit(row, text)
    harmed = ok and not new
    return dict(
        n=1, baseline=ok, pooled=new, harmed=int(harmed), rescued=int(new and not ok),
        any_view=int(any(hits)), any_with_baseline=int(ok or any(hits)),
        agreement=int(len(set(raw)) == 1), mixed=int(len(set(hits)) > 1),
        harm_center_missed=int(harmed and not hits[0]),
        harm_all_missed=int(harmed and not any(hits)),
        harm_identical_misses=int(harmed and not any(hits) and len(set(raw)) == 1),
        harm_contains_correct=int(harmed and any(hits)),
        harm_output_seen=int(harmed and text in raw),
    )


def report(args, inputs):
    for suite, n in (("hme_dev", 25), ("hme_check", 75)):
        for model in MODELS:
            rows, systems = matrix_data(args.phase, model, [suite], args.bench, inputs)
            old, previous = matrix_data(args.reference, model, [suite], args.bench, inputs)
            if rows != old or len(rows) != n:
                raise ValueError("Expected identical complete formula manifests")
            counts = Counter()
            for row in rows:
                k = row["sample_id"]
                base = systems["baseline"][k]
                if any(base[f] != previous["baseline"][k][f]
                       for f in ("token_ids", "pred", "at_limit", "n_tokens")):
                    raise ValueError("Native decoder changed")
                counts.update(outcome(row, base, systems["formula_phase"][k]))
            yield dict(suite=suite, model=model, **counts)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--bench", type=Path, default=Path("data/benchmarks"))
    cli.add_argument("--phase", type=Path, required=True)
    cli.add_argument("--reference", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    inputs = {str(__file__): digest(__file__)}
    print(write_table(report(args, inputs), args.output), "formula view comparisons")
    save(args.output.with_suffix(".inputs.json"), dict(inputs=inputs, output=digest(args.output)))

"""Disjoint, sample-weighted OCR metrics within one suite, model and method."""

from collections import defaultdict
from statistics import fmean

from ..progress import progress
from .context import event
from .formula_metrics import formula_canon_cer
from .omni_edit import edit_counts, page_edit, page_id


DATASETS = {
    "omnidocbench_block": "OmniDocBench",
    "omnidocbench": "OmniDocBench",
    "omnidoc_real_plain": "OmniDocBench",
    "real5_omnidocbench_block": "Real5-OmniDocBench",
    "real5_omnidocbench": "Real5-OmniDocBench",
    "chaos_bench_block": "CHAOS-Bench",
    "viscgec": "VisCGEC",
    "synth_ctrl": "Synthetic control",
    "cf_colspan": "Counterfactual Table",
    "cf_rowspan": "Counterfactual Table",
    "cf_crossrow_lex": "Counterfactual Table",
    "funsd_word": "FUNSD",
}


def dataset_name(source):
    if source.startswith("omnidoc16_"):
        return "OmniDocBench 1.6"
    if source.startswith("context_"):
        return "Context · " + source.removeprefix("context_")
    return DATASETS.get(source, source)


def average(values):
    return fmean(values) if values else None


def errors(samples, key):
    values = [s[key] for s in samples if key in s]
    exact = values.count(0)
    return {
        f"{key}_n": len(values),
        f"{key}_cer": average(values),
        f"{key}_exact": exact if values else None,
        f"{key}_exact_rate": exact / len(values) if values else None,
    }


def aggregate(samples):
    """All denominators refer to the current slice. Missing labels do not imply a zero error."""
    spans = sum(s.get("spans", 0) for s in samples)
    faithful = sum(s.get("faithful", 0) for s in samples)
    latency = sum(s["latency"] for s in samples)
    base = sum(s["base_latency"] for s in samples)
    tables = [s for s in samples if "teds" in s]
    bvce = [s for s in tables if "verified" in s]
    events = [s["correct"] for s in samples if "correct" in s]
    return dict(
        sources=",".join(sorted({s["source"] for s in samples})),
        prediction_runs=",".join(sorted({s["run"] for s in samples})),
        n=len(samples),
        sample_groups=len({s["group"] for s in samples}),
        **page_edit(samples, "text_edit"),
        **page_edit(samples, "formula_edit"),
        **errors(samples, "ocr"),
        **errors(samples, "formula"),
        formulas=sum("formula" in s for s in samples),  # Original matrix column name
        formula_raw_cer=average([s["cer"] for s in samples if "formula" in s]),
        **errors(samples, "document"),
        clear_text_cer=average(
            [s["ocr"] for s in samples if "ocr" in s and s["quadrant"] == "Q2_normal_clear"]
        ),
        degraded_text_cer=average(
            [s["ocr"] for s in samples if "ocr" in s and s["quadrant"] == "Q3_degraded_normal"]
        ),
        spans=spans,
        faithful=faithful,
        recall=faithful / spans if spans else None,
        tables=len(tables),
        teds=average([s["teds"] for s in tables]),
        teds_s=average([s["teds_s"] for s in tables]),
        bvce_verified=sum(s["verified"] for s in bvce) if bvce else None,
        bvce_accepted=sum(s["accepted"] for s in bvce) if bvce else None,
        event_n=len(events),
        event_accuracy=average(events),
        at_limit=sum(s["at_limit"] for s in samples),
        latency_s=latency / len(samples),
        ratio=latency / base if base else None,
    )


def breakdown(rows, preds, details, arch, *, label=None):
    datasets = defaultdict(list)
    slices = defaultdict(list)
    events = {}
    for row in progress(rows, f"Metrics {label}") if label else rows:
        sid = row["sample_id"]
        p, s = preds[sid], details[sid]
        source, task, quadrant = row["source"], row["task"], row["quadrant"]
        dataset = dataset_name(source)
        s.update(
            source=source,
            group=row["group_id"],
            quadrant=quadrant,
            run=p.get("experiment_id", "legacy"),
            at_limit=p["at_limit"],
            latency=p["latency_s"],
        )
        if (
            dataset in {"OmniDocBench", "OmniDocBench 1.6", "Real5-OmniDocBench"}
            and task in ("text", "formula")
            and row.get("gt")
        ):
            s["page"] = page_id(row)
            s[task + "_edit"] = edit_counts(task, row["gt"], p["pred"])
        if task == "text" and "cer" in s:
            s["ocr"] = s["cer"]
        elif task == "document" and "cer" in s:
            s["document"] = s["cer"]
        elif task == "formula" and row.get("gt"):
            s["formula"] = formula_canon_cer(row["gt"], p["pred"])
        elif task == "table" and "n_candidates" in p:
            s.update(verified=p["n_candidates"] > 1, accepted=p["selected"] != "base")
        if source.startswith("context_") and (task != "table" or arch == "paddle"):
            counts = events.setdefault(row["kind"], {"correct": 0, "n": 0})
            s["correct"] = int(event(row, p["pred"]) == row["x"])
            counts["correct"] += s["correct"]
            counts["n"] += 1
        datasets[dataset].append(s)
        slices[dataset, source, task, quadrant].append(s)
    return (
        {name: aggregate(group) for name, group in sorted(datasets.items())},
        [
            dict(dataset=name, source=src, task=task, quadrant=q, **aggregate(group))
            for (name, src, task, q), group in sorted(slices.items())
        ],
        events,
    )

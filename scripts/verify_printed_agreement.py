#!/usr/bin/env python3
"""Compare exhaustive printed-word crops with the on-demand path, including refusals."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

from probe_printed_blocks import checked, entry_path, protocol, rows_for
from run_hncd_config import load_config
from score_dataset_metrics import matrix_data

from ocr_mech.config import digest, read, save
from ocr_mech.experiments import printed_blocks
from ocr_mech.interventions.word_consensus import revise
from ocr_mech.metrics.dataset_scores import DATASETS
from ocr_mech.metrics.mini_cases import LOCAL
from ocr_mech.report.evidence_tables import write_table


def observation(base, direct, regions):
    """A change in the selected box can be invisible to transcript-only checks."""
    raw = base["pred"]
    fast = direct["edits"]
    full = printed_blocks.candidates(base, regions)["agreement"]
    if direct["triggers"] != len(fast) or revise(raw, fast) != direct["pred"]:
        raise ValueError("Bad direct spelling edits")
    if fast and (direct["at_limit"] or base["at_limit"]):
        raise ValueError("Accepted a change on a truncated output")
    decision = revise(raw, full)
    mismatch = direct["pred"] != decision
    budget = direct.get("reason") == "budget_or_encoding"
    if budget and direct["pred"] != raw:
        raise ValueError("Rejection changed the transcript")
    return Counter(
        n=1, words=sum(len(line["words"]) for line in regions), checked=direct["checked"],
        original_at_limit=int(base["at_limit"]), rejected=int(budget),
        direct_edits=len(fast), exhaustive_edits=len(full), different_text=int(mismatch),
        different_edits=int(sorted(fast, key=printed_blocks.key) != sorted(full, key=printed_blocks.key)),
        unaccounted_text=int(mismatch and not budget),
    )


def compare(args, cfg, inputs):
    root = Path(cfg["bench_root"])
    suites = ("mini", "virgin", "virgin_v2")
    for model in ("paddle18", "paddle16", "ovis"):
        for suite in suites:
            path = args.matrix / suite / model / "run.json"
            run = read(path)
            if run["methods"]["printed_agreement"] != cfg["optional_methods"]["printed_agreement"]:
                raise ValueError("Unexpected direct method")
            rows, systems = matrix_data(args.matrix, model, [suite], root, inputs)
            expected = rows_for(cfg, suite)
            subset = {r["sample_id"] for r in expected}
            if [r for r in rows if r["sample_id"] in subset] != expected:
                raise ValueError("Different image or task in locked suite")
            groups = defaultdict(Counter)
            for row in expected:
                key = row["sample_id"]
                source = entry_path(args, suite, row, "pp6")
                data = checked(source, protocol(args, root / row["image"]))
                inputs[str(source)] = digest(source)
                counts = observation(systems["baseline"][key], systems["printed_agreement"][key], data)
                groups[(DATASETS | LOCAL)[row["source"]]].update(counts)
            for dataset, values in groups.items():
                yield dict(model=model, suite=suite, dataset=dataset, **values)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--matrix", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--device", default="cuda:0", help="Device used to populate the word cache")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    inputs = {str(f): digest(f) for f in (__file__, args.config)}
    data = list(compare(args, load_config(args.config), inputs))
    if sum(r["n"] for r in data) != 3 * 372:
        raise ValueError("Incomplete printed-region audit")
    print(write_table(data, args.output), "comparisons")
    save(args.output.with_suffix(".inputs.json"), dict(inputs=inputs, output=digest(args.output)))

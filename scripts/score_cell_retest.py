#!/usr/bin/env python3
"""Compare direct outcomes of protecting all detected grids vs only wide ones."""

from argparse import ArgumentParser
from pathlib import Path

from evidence_ctc import load_control
from score_dataset_metrics import matrix_data
from ocr_mech.config import digest, read, save
from ocr_mech.metrics import paired_blocks
from ocr_mech.metrics.dataset_scores import matrix_pair
from ocr_mech.metrics.evidence import measure
from ocr_mech.report.evidence_tables import MODELS, write_table


ROOT = Path(__file__).resolve().parents[1]
METHODS = (
    "baseline", "cover_lines", "ctc_only", "grid_line", "grid_fields",
    "spanning_line", "spanning_fields",
)
CONTRASTS = (
    ("baseline", "grid_line"),
    ("spanning_line", "grid_line"),
    ("baseline", "grid_fields"),
    ("cover_lines", "grid_fields"),
    ("ctc_only", "grid_fields"),
    ("spanning_fields", "grid_fields"),
)


def mask_decisions(systems):
    ids = systems["baseline"].keys()
    if any(systems[name].keys() != ids for name in METHODS):
        raise ValueError("Need the same rows for every decision")
    masks = {}
    for name in ("grid", "spanning"):
        line, joint = (systems[name + "_" + s] for s in ("line", "fields"))
        yes = {k for k in ids if line[k]["masked_input"]}
        if any(line[k]["masked_input"] != joint[k]["masked_input"] for k in ids):
            raise ValueError("Unpaired masked reads")
        masks[name] = yes
    if not masks["grid"] <= masks["spanning"]:
        raise ValueError("Spanning rule refused more masks than plain protection")
    return masks


def comparisons(rows, tables, model, cohort):
    base = tables[model]
    ids = {r["sample_id"] for r in rows}
    groups = []
    if cohort == "omit_limits":
        ids -= {k for s in tables.values() for k, v in s["baseline"].items() if v["at_limit"]}
    for row in rows:
        if row["sample_id"] in ids:
            groups.append(row)
    if not groups:
        raise ValueError("Empty scoring set")
    subset = {m: {key: base[m][key] for key in ids} for m in METHODS}
    active = mask_decisions(subset)
    diff = active["spanning"] - active["grid"]
    info = dict(
        model=model, subset=cohort, dropped=len(rows) - len(groups),
        masked=len(active["grid"]), mask_disagreements=len(diff),
    )
    pairs = [("baseline", m, True) for m in METHODS]
    pairs.extend((a, b, True) for a, b in CONTRASTS if a != "baseline")
    for score in measure(groups, subset, matrix_pair, pairs):
        a, b = score["reference"], score["method"]
        record = dict(**info, **score)
        if a.startswith("spanning"):
            record["changes_on_disagreement"] = sum(
                subset[a][k]["pred"] != subset[b][k]["pred"] for k in diff
            )
            record["changes_elsewhere"] = score["changed"] - record["changes_on_disagreement"]
        if cohort == "all" and (a, b) in CONTRASTS:
            test = paired_blocks.block_gain(groups, subset[a], subset[b])
            record.update(
                gain=test["gain"], winning_groups=test["wins"], losing_groups=test["losses"],
                saved_without_best=test["saved_without_best"], probability=test["probability"],
            )
        yield record


def scores(path, bench, inputs):
    lock = ROOT / "configs/datasets/cell_retest.lock.json"
    inputs[str(lock)] = digest(lock)
    expected = read(lock)["manifests"]
    for suite, n in (("hwdb_cells", 460), ("vis_cells", 48)):
        if digest(path / suite / "manifest.jsonl") != expected[suite]:
            raise ValueError("Unexpected sample IDs")
        control = load_control(path / suite, inputs)
        if not control or len(control) != n:
            raise ValueError("Incomplete PP6 control")
        shared = common = None
        tables = {}
        for m in MODELS:
            result = matrix_data(path, m, [suite], bench, inputs)
            if not result:
                raise ValueError(f"Missing predictions for {m}")
            rows, methods = result
            if len(rows) != n or (shared is not None and shared != rows):
                raise ValueError("Different samples for different VLMs")
            shared = rows
            tables[m] = dict(methods, ctc_only=control)
            active = mask_decisions(tables[m])
            if common is not None and active != common:
                raise ValueError("Model-specific mask decision")
            common = active
        for m in MODELS:
            for part in ("all", "omit_limits"):
                yield from comparisons(shared, tables, m, part)


def main(args):
    inputs = {p: digest(p) for p in (__file__, paired_blocks.__file__)}
    rows = list(scores(args.matrix, args.bench, inputs))
    tests = [r for r in rows if "probability" in r]
    if len({(r["dataset"], r["model"], r["reference"], r["method"]) for r in tests}) != 36:
        raise ValueError("Expected 36 different tests")
    adjusted = paired_blocks.holm([t["probability"] for t in tests])
    for r, adjusted_p in zip(tests, adjusted, strict=True):
        p = r.pop("probability")
        r.update(p_exact=str(p), p=float(p), p_holm=float(adjusted_p))
    print(write_table(rows, args.output), "comparisons,", len(tests), "adjusted")
    save(args.output.with_suffix(".inputs.json"), dict(inputs=inputs, output=digest(args.output)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--bench", type=Path, default=ROOT / "data/benchmarks")
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())

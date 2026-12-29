#!/usr/bin/env python3
"""Recreate grid decisions without using grid predictions, then compare with direct inference."""

from argparse import ArgumentParser
from pathlib import Path

from run_hncd_config import load_config
from score_dataset_metrics import matrix_data
from score_evidence import SETS, load_lines
from ocr_mech.config import digest, read, save
from ocr_mech.metrics import grid_lines
from ocr_mech.metrics.dataset_scores import matrix_pair
from ocr_mech.metrics.evidence import measure
from ocr_mech.report.evidence_tables import MODELS, write_table


DIRECT = ("baseline", "grid_line", "grid_fields")
LOCKS = dict(transfer="line_transfer", hwdb_passage="line_transfer", followup="evidence_lines",
             recheck="line_recheck", grid_check="grid_check")


def masks_and_changes(rows, direct, replayed, which):
    """Count disagreement even if the edit score happens to be identical."""
    changed_mask = changed_ids = changed_text = exposed = 0
    for row in rows:
        k = row["sample_id"]
        x, y = direct[which][k], replayed[which][k]
        if which != "baseline":
            mask = x["masked_input"]
            exposed += int(mask)
            changed_mask += int(mask != y.get("masked_input", False))
        if which != "grid_fields":
            changed_ids += int(x["token_ids"] != y["token_ids"])
        changed_text += int(x["pred"] != y["pred"])
    return dict(
        masked=exposed, mask_drift=changed_mask, text_drift=changed_text,
        id_drift=changed_ids if which != "grid_fields" else "",
    )


def check_protocol(cfg, model, left, right, expected):
    for name, settings in (
        ("model", cfg["models"][model]), ("seed", cfg["seed"]), ("runtime", cfg["runtime"]),
        ("manifest_sha256", expected), ("local_weights", left["local_weights"]),
    ):
        if left[name] != settings or right[name] != settings:
            raise ValueError(f"Incompatible {name}")
    for record, which in ((left, ("baseline", "line_prefilter", "filtered_fields")),
                          (right, DIRECT)):
        for name in which:
            if record["methods"][name] != (cfg["methods"] | cfg["optional_methods"])[name]:
                raise ValueError(f"Unexpected {name} design")


def run(args, cfg, inputs):
    bench = Path(cfg["bench_root"])
    for cohort in args.cohorts:
        suites = SETS[cohort]
        lock = Path("configs/datasets") / (LOCKS[cohort] + ".lock.json")
        inputs[str(lock)] = digest(lock)
        expected = read(lock)["manifests"]
        for model in MODELS:
            for suite in suites:
                old, new = (read(p / suite / model / "run.json") for p in (args.matrix, args.direct))
                check_protocol(cfg, model, old, new, expected[suite])
            rows, systems = matrix_data(args.matrix, model, suites, bench, inputs)
            repeat, fresh = matrix_data(args.direct, model, suites, bench, inputs)
            if rows != repeat:
                raise ValueError("Different image sets")
            prior = load_lines(args.matrix, suites, model, systems, inputs, require_ctc=True)
            # Exclude every direct grid output, including for the same-matrix software control.
            prior = {k: prior[k] for k in ("baseline", "checked_fields")}
            prior.update({k: systems[k] for k in ("line_prefilter", "filtered_fields")})
            proposed = grid_lines.replay(bench, rows, prior)[0]
            proposed["baseline"] = prior["baseline"]
            for source in sorted({r["source"] for r in rows}):
                group = [r for r in rows if r["source"] == source]
                pool = {k: fresh[k] for k in DIRECT}
                pool["cover_lines"] = systems["cover_lines"]
                for name in DIRECT:
                    pool["replay_" + name] = proposed[name]
                diffs = {k: masks_and_changes(group, fresh, proposed, k) for k in DIRECT}
                pairs = [("baseline", k, True) for k in DIRECT]
                pairs += [("replay_" + k, k, True) for k in DIRECT]
                pairs += [("cover_lines", k, True) for k in DIRECT[1:]]
                for result in measure(group, pool, matrix_pair, pairs):
                    yield dict(model=model, cohort=cohort, **diffs[result["method"]], **result)
            print(cohort, model, len(rows), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--matrix", type=Path, required=True)
    p.add_argument("--direct", type=Path, required=True)
    p.add_argument("--cohorts", nargs="+", choices=LOCKS, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if len(set(args.cohorts)) != len(args.cohorts):
        p.error("Repeated cohort")
    if args.matrix.resolve() == args.direct.resolve() and args.cohorts != ["grid_check"]:
        p.error("Use a separate direct matrix for a second run")
    inputs = {str(f): digest(f) for f in (__file__, args.config, grid_lines.__file__)}
    print(write_table(run(args, load_config(args.config), inputs), args.output), "comparisons")
    save(args.output.with_suffix(".inputs.json"), dict(inputs=inputs, output=digest(args.output)))

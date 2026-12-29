#!/usr/bin/env python3
"""Collect fixed and revised choices, including matched changes on literal word crops."""

from argparse import ArgumentParser, Namespace
from pathlib import Path

import probe_word_literal as literal
from run_hncd_config import load_config
from score_dataset_metrics import matrix_data
from score_evidence import SETS
from score_scope_review import line_data
from ocr_mech.config import digest, read, save
from ocr_mech.interventions import revised_review, word_literal, word_support
from ocr_mech.metrics.dataset_scores import matrix_pair
from ocr_mech.metrics.evidence import measure
from ocr_mech.metrics.word_repair import differences
from ocr_mech.report import revisions
from ocr_mech.report.evidence_tables import MODELS, read_csv, write_table
from ocr_mech.report.miniset_table import WORD_ROWS


def legacy_lines(root, bench, inputs):
    args = Namespace(matrix=root / "legacy", lines=root / "history", bench=bench)
    pairs = [
        ("baseline", "baseline"), ("baseline", "spanning_fields"),
        ("baseline", "grid_fields"), ("spanning_fields", "grid_fields"),
    ]
    for cohort in ("mini", "archive"):
        suites = SETS[cohort]
        for model in MODELS:
            rows, outputs = matrix_data(args.matrix, model, suites, bench, inputs)
            cases = [r for r in rows if r["granularity"] == "line"]
            direct = line_data(args, model, suites, cases, outputs["baseline"], inputs)
            pool = {k: direct[k] for _, k in pairs}
            for r in measure(cases, pool, matrix_pair, [(a, b, True) for a, b in pairs]):
                yield dict(cohort=cohort, model=model, protocol="dataset", **r)


def word_outputs(root, cfg, model, suite, pinned, inputs):
    control, single = root / "word-control", root / "word-once"
    rows = literal.controls.manifest(Path(cfg["bench_root"]), suite)
    records = literal.prior.systems(cfg, control, model, suite, rows, inputs)
    data = []
    for row, (outputs, flags) in zip(rows, records, strict=True):
        name = row["sample_id"] + ".json"
        src = control / suite / model / name
        saved = read(src)
        raw = saved["item"]
        triggered = bool(flags["gap_ctc"])
        gap = None
        if triggered:
            path = single / suite / model / name
            expected = dict(
                original=inputs[str(src)], driver=digest(literal.__file__),
                extra=inputs[str(control / suite / "pp6" / name)],
                policy=digest(word_literal.__file__), eligibility=digest(word_support.__file__),
                device=saved["protocol"]["device"],
            )
            inputs[str(path)] = digest(path)
            observation = read(path)
            if observation["protocol"] != expected or inputs[str(path)] != pinned[str(path)]:
                raise ValueError(f"Changed word prediction {path}")
            gap = observation["item"]
        choices, _ = literal.combine(outputs, raw["raw"], raw["gap"], gap, triggered)
        data.append(choices)
    return rows, data


def words(root, cfg, inputs):
    path = root / "word-once" / "effects.inputs.json"
    inputs[str(path)] = digest(path)
    pinned = read(path)["inputs"]
    names = {"baseline": "raw", "ctc_only": "pp6", "confirmed_insert": "confirmed_insert",
             "gap_once": "gap_once"}
    for model in MODELS:
        for suite in dict.fromkeys(k[0] for k in WORD_ROWS):
            rows, data = word_outputs(root, cfg, model, suite, pinned, inputs)
            for s, kind, _, n in WORD_ROWS:
                if suite != s:
                    continue
                indices = [i for i, r in enumerate(rows) if kind == "all" or kind == r["kind"]]
                subset = [rows[i] for i in indices]
                if len({r["sample_id"] for r in subset}) != n or len(indices) != n:
                    raise ValueError("Incomplete word set")
                values = [data[i] for i in indices]
                for ref, method in [("baseline", m) for m in names] + [("confirmed_insert", "gap_once")]:
                    r = differences(subset, values, names[ref], names[method])
                    yield dict(
                        cohort=f"{s}_{kind}", dataset="CHAOS-Bench" if s in ("siblings", "repeat")
                        else "FUNSD", model=model, protocol="word_box", task="word",
                        n=n, groups=r["groups"], chars=r["chars"], metric="accuracy",
                        reference=ref, method=method, accuracy=r["accuracy"], delta=r["delta"],
                        ci_low=r["low"], ci_high=r["high"], changed=r["changes"],
                        perfect=r["exact"], base_perfect=r["exact"] - r["rescued"] + r["harmed"],
                        wins=r["rescued"], losses=r["harmed"], rescued=r["rescued"], harmed=r["harmed"],
                    )


def collect(args, cfg, inputs):
    for path in args.input:
        inputs[str(path)] = digest(path)
        for row in read_csv([path]):
            if "subset" in row:
                if row["subset"] != "all":
                    continue
                row.update(cohort="cells", protocol="dataset")
            yield row
    if not args.subset or args.legacy:
        yield from legacy_lines(args.root, Path(cfg["bench_root"]), inputs)
    if not args.subset or args.words:
        yield from words(args.root, cfg, inputs)


def main(args):
    cfg = load_config(args.config)
    files = [args.config, args.frozen, __file__, revisions.__file__, revised_review.__file__,
             literal.__file__, literal.prior.__file__]
    inputs = {str(p): digest(p) for p in files}
    table = revisions.assemble(
        read_csv([args.frozen]), collect(args, cfg, inputs), complete=not args.subset,
    )
    if args.markdown:
        content = revisions.render(table)
        args.markdown.parent.mkdir(exist_ok=True, parents=True)
        args.markdown.write_text(content, encoding="utf8")
    print(write_table(table, args.output), "matched comparisons")
    save(args.root / (args.output.stem + ".inputs.json"), dict(inputs=inputs, output=digest(args.output)))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--frozen", type=Path, required=True)
    p.add_argument("--input", nargs="+", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--markdown", type=Path)
    p.add_argument("--subset", action="store_true", help="Only for inspecting complete cohorts")
    p.add_argument("--legacy", action="store_true", help="Include historical lines in subset mode")
    p.add_argument("--words", action="store_true", help="Include word crops in subset mode")
    main(p.parse_args())

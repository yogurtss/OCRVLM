#!/usr/bin/env python3
"""Rescore both readings after the same optional notation changes. Keep all references fixed."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import fmean

from score_dataset_metrics import matrix_data
from score_formula_cdm import runtime_id
from ocr_mech.config import digest, read, save
from ocr_mech.metrics import formula_cdm as cdm
from ocr_mech.metrics import ocr_notation as notation
from ocr_mech.metrics import omni_upstream as upstream
from ocr_mech.metrics.dataset_scores import DATASETS, OMNI, REAL, evaluate
from ocr_mech.metrics.evidence import grid_controls
from ocr_mech.metrics.mini_cases import ARCHIVE, archive_groups
from ocr_mech.report.evidence_tables import MODELS, write_table


MATRICES = (
    ("legacy", ARCHIVE, "cdm-archive-complete"),
    ("docs", ("public_dev", "screen_check", "public_test"), "cdm-docs-complete"),
)


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def observe(path, inputs, expected=None):
    value = digest(path)
    if inputs.setdefault(str(path), value) != value or (expected is not None and value != expected[str(path)]):
        raise ValueError(f"Stale input {path}")
    return read(path)


class Renderer:
    def __init__(self, args, inputs):
        cdm.init_renderer()
        self.strip, self.render, runtime = cdm.load_cdm(args.root/"cdm", args.lock, args.upstream)
        self.profile = runtime_id(args, runtime)
        self.version = fingerprint(self.profile)
        self.known = {}
        self.extra = {}
        self.cached = args.cached
        self.inputs = inputs
        self.work = args.output/"render"
        if not re.fullmatch(r"[a-zA-Z0-9_.-]+(/[a-zA-Z0-9_.-]+)*", str(self.work)) or ".." in self.work.parts:
            raise ValueError("Use a simple relative work directory")
        for label in ("cdm-blocks", *(t[2] for t in MATRICES)):
            note = observe(args.root/(label+".inputs.json"), inputs)
            path = args.root/(label+".csv")
            inputs[str(path)] = digest(path)
            if (self.profile != note["renderer"] or self.version != note["fingerprint"]
                    or inputs[str(path)] != note["output_sha256"]):
                raise ValueError(f"Inconsistent CDM runtime or scores for {label}")
            for key, row in note["pairs"].items():
                if row != self.known.setdefault(key, row):
                    raise ValueError("Disagreement across original metrics")
        if not self.cached:
            (self.work/"tmp").mkdir(parents=True, exist_ok=True)
            if self.compute(("x+y=2", "x+y=2"))["f1"] != 1 or self.compute(("x+y=2", "x-y=2"))["f1"] != .8:
                raise ValueError("Renderer failed self-check")

    def compute(self, pair):
        return cdm.evaluate(pair, self.render, self.work/"tmp")

    def lookup(self, truth, pred, *, changed=False, self_pair=False):
        pair = (cdm.normalize(truth, self.strip, prediction=self_pair),
                cdm.normalize(pred, self.strip, prediction=True))
        key = fingerprint(pair)
        if key in self.known:
            return self.known[key]
        if not changed:
            raise ValueError("Original formula absent from CDM receipts")
        if key not in self.extra:
            path = self.work/self.version/(key+".json")
            if not self.cached and not path.exists():
                save(path, dict(pair=key, profile=self.version, metrics=self.compute(pair)))
            value = observe(path, self.inputs)
            if value["pair"] != key or value["profile"] != self.version:
                raise ValueError("Unexpected formula cache identity")
            self.extra[key] = value["metrics"]
        return self.extra[key]


def material(args, model, inputs):
    folder = args.root/"final-audit"
    note = observe(folder/"mini.inputs.json", inputs)
    for split in ("lock", "dev"):
        path = args.bench/f"mini_suite/mini_paddle_{split}.jsonl"
        inputs[str(path)] = digest(path)
        rows = list(map(json.loads, path.read_text().splitlines()))
        outputs = observe(folder/split/(model+".json"), inputs, note["inputs"])
        if (inputs[str(path)] != note["inputs"][str(path)] or len(rows) != len(outputs)
                or set(outputs) != {r["sample_id"] for r in rows}):
            raise ValueError("Changed mini or incomplete source")
        values = {k: (v["texts"]["baseline"], v["texts"]["retained_checked"]) for k, v in outputs.items()}
        yield split, rows, values
    for name, suites, label in MATRICES:
        visited = {}
        path = args.root/name
        rows, methods = matrix_data(path, model, suites, args.bench, visited)
        pinned = observe(args.root/(label+".inputs.json"), inputs)["inputs"]
        # The archive added methods after the first CDM run. The files actually
        # supplying both transcriptions and every manifest must still match it.
        extended = {}
        for p, value in visited.items():
            if Path(p).name in {"manifest.jsonl", "baseline.jsonl", "document_evidence.jsonl"}:
                if pinned[p] != value:
                    raise ValueError(f"Original document input has changed {p}")
            elif Path(p).name == "run.json" and pinned.get(p) != value:
                if name == "legacy" and not extended:
                    extended = observe(args.root/"priority-archive.inputs.json", inputs)["inputs"]
                if extended.get(p) != value:
                    raise ValueError(f"Unknown model configuration {p}")
        inputs.update(visited)
        margin = read(path/suites[0]/model/"run.json")["methods"]["document_evidence"]["grid"]["margin"]
        base = methods["baseline"]
        review = grid_controls(base, methods["document_evidence"], margin)["document_guard"]
        values = {k: (u["pred"], review[k]["pred"]) for k, u in base.items()}
        if name == "legacy":
            rows = archive_groups(rows)
        yield name, rows, values


def report(cohort, model, rows, readings, pair, renderer, changes):
    first = rows[0]
    task = first["task"]
    dataset = DATASETS[first["source"]]
    texts = {r["sample_id"]: notation.variants(task, *readings[r["sample_id"]]) for r in rows}
    methods = next(iter(texts.values()))
    units = {}
    for key in methods:
        out = {k: {"pred": v[key]} for k, v in texts.items()}
        units[key] = evaluate(rows, out, pair)
    for name, (stats, accuracy, _) in units.items():
        source = {"native_format": "native", "review_format": "review", "retain": "review_format"}.get(name, name)
        old, ref, _ = units[source]
        matched, amended = [], 0
        for r in rows:
            k = r["sample_id"]
            values = texts[k]
            a, b = values[source], values[name]
            prior = score = agreement = None
            if renderer and task == "formula":
                before = renderer.lookup(r["gt"], a)
                after = renderer.lookup(r["gt"], b, changed=a != b)
                prior, score = before["f1"], after["f1"]
                matched.append(after)
                if a != b:
                    agreement = renderer.lookup(a, b, changed=True, self_pair=True)["f1"]
            if a != b:
                amended += 1
                d, n = pair(dataset, task, r["gt"], a)
                e, m = pair(dataset, task, r["gt"], b)
                changes.append(dict(cohort=cohort, model=model, dataset=dataset, task=task, method=name,
                                    id=fingerprint(k), before_errors=d, before_size=n, errors=e, size=m,
                                    before_cdm=prior, cdm=score, cdm_between_predictions=agreement))
        metric = task+"_edit"
        yield dict(cohort=cohort, model=model, dataset=dataset, task=task, method=name,
                   n=len(rows), pages=stats["pages"], score=stats[metric], delta_format=stats[metric]-old[metric],
                   changed=amended, wins=sum(a > b for a, b in zip(accuracy, ref, strict=True)),
                   losses=sum(a < b for a, b in zip(accuracy, ref, strict=True)),
                   cdm=fmean(v["f1"] for v in matched) if matched else None,
                   failed=sum(v["status"] != "ok" for v in matched) if matched else None)


def run(args):
    inputs = {str(p): digest(p) for p in (__file__, notation.__file__, cdm.__file__, upstream.__file__)}
    engine = Renderer(args, inputs) if args.render else None
    pair = upstream.upstream_pairs(args.upstream)
    scores, changes = [], []
    for model in MODELS:
        for cohort, rows, readings in material(args, model, inputs):
            pieces = defaultdict(list)
            for r in rows:
                if DATASETS.get(r["source"]) in (OMNI, REAL) and r["task"] in ("text", "formula"):
                    pieces[r["source"], r["task"]].append(r)
            for batch in pieces.values():
                scores.extend(report(cohort, model, batch, readings, pair, engine, changes))
            print(model, cohort, len(pieces), "slices checked", flush=True)
    outputs = {}
    for name, table in (("scores", scores), ("changes", changes)):
        output = args.output/(name+".csv")
        print(write_table(table, output), output)
        outputs[name] = digest(output)
    save(args.output/"inputs.json", dict(inputs=inputs, outputs=outputs, renderer=engine.profile if engine else None,
                                        revisions=upstream.REVISIONS))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--bench", type=Path, default=Path("data/benchmarks"))
    cli.add_argument("--root", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--upstream", type=Path, default=Path("runs/tri_audit/dataset_scores"))
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/notation"))
    cli.add_argument("--lock", type=Path, default=Path("configs/datasets/omni_cdm.lock.json"))
    cli.add_argument("--render", action="store_true", help="Include CDM with the original pinned offline renderer")
    cli.add_argument("--font", type=Path)
    cli.add_argument("--cached", action="store_true", help="Disallow any new formula rendering")
    opts = cli.parse_args()
    if opts.render and not opts.font:
        cli.error("Supply --font matching the previous CDM runs")
    run(opts)

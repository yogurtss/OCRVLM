#!/usr/bin/env python3
"""Replay word likelihood checks after removing nuisance directions from both hypotheses."""

from argparse import ArgumentParser, Namespace
from collections import Counter
from pathlib import Path

from PIL import Image

import audit_registered as parent
from audit_checked_mini import adjusted, batches
from audit_matched_letters import BASES, checked_input
from benchmark_frozen_mini import fingerprint
from probe_spaced_blocks import memo
import read_word_residual as app
from run_hncd_config import load_config
from ocr_mech.config import digest, read, save
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs
from ocr_mech.metrics.paired_blocks import exchange
from ocr_mech.report.evidence_tables import MODELS, write_table


rules = app.rules
MAIN, REF, TESTS = rules.MAIN, rules.REFERENCE, rules.METHODS


class Audit:
    def __init__(self, args, cfg):
        self.args, self.cfg = args, cfg
        self.prior = args.root/"registered"
        self.inputs = {}
        self.note = self.prior/(args.stage+".inputs.json")
        self.check = checked_input(self.note, self.inputs)
        receipt = read(self.note)
        if receipt["revisions"] != REVISIONS:
            raise ValueError("Changed scoring implementations")
        self.protocol = receipt["protocol"]
        for filename in receipt["inputs"]:
            self.check(Path(filename))
        for key, sha in receipt["outputs"].items():
            path = self.prior/(key+".csv")
            if digest(path) != sha:
                raise ValueError("Changed prior table")
            self.inputs[str(path)] = sha
        for path in (args.config, args.font, args.alternative, app.prior.__file__,
                     rules.prior.__file__, rules.print_alignment.__file__, rules.word_fit.__file__):
            self.check(path)
        files = [__file__, parent.__file__, app.__file__, rules.__file__, args.font, args.alternative]
        code = {str(f): digest(f) for f in files}
        self.inputs.update(code)
        self.stamp = fingerprint(dict(code=code, faces=[str(args.font), str(args.alternative)]))
        self.engine = rules.prior.Registered([args.font, args.alternative])

    def variant(self, path, parent_row, tokenizer, limit):
        source, before = parent_row["source"], parent_row["before"]
        obs_key = parent_row["evidence"]
        log = self.prior/"measurements"/obs_key[:2]/(obs_key+".json")
        entry = read(log)
        identity = dict(protocol=self.protocol, image=self.inputs[str(path)], text=source)
        if (digest(log) != self.inputs[str(log)] or fingerprint(identity) != obs_key
                or entry["identity"] != identity or entry["digest"] != fingerprint(entry["result"])):
            raise ValueError("Unmatched word sample")
        evidence = entry["result"]
        previous = app.prior.review(source, before, evidence, tokenizer, limit, (REF,))["results"][REF]
        if previous != parent_row["results"][REF] or evidence["layout"] != parent_row["layout"]:
            raise ValueError("Different starting edits")
        stamp = dict(version=self.stamp, observation=obs_key, digest=entry["digest"])
        key = fingerprint(stamp)
        dest = self.args.output/"measurements"/key[:2]/(key+".json")

        def sample():
            with Image.open(path) as image:
                return rules.observe(image, evidence, self.engine, controls=True)

        tests = memo(dest, stamp, sample, self.args, self.inputs)
        outputs = app.decide(source, before, previous, evidence, tests, tokenizer, limit, TESTS)
        return dict(source=source, before=before, evidence=key, results=outputs)

    def batch(self, part, name, paths, paired=False):
        old = read(self.check(self.prior/part/(name+".json")))
        if old.keys() != paths.keys():
            raise ValueError("Unexpected input cases")
        tok, limit = ((parent.Characters(), 512) if part == "fixed"
                      else parent.peers.tokenizers(self.cfg, name))
        records = {}
        for i, (key, row) in enumerate(old.items(), 1):
            files = paths[key] if paired else {arm: paths[key] for arm in BASES}
            if files.keys() != row.keys():
                raise ValueError("Incomplete pair")
            records[key] = {k: self.variant(p, row[k], tok, limit) for k, p in files.items()}
            if i % 100 == 0 or i == len(old):
                print(part, name, i, "of", len(old), flush=True)
        path = self.args.output/part/(name+".json")
        save(path, records)
        self.inputs[str(path)] = digest(path)
        return records

    def publish(self, tables):
        outputs = {}
        for name, table in tables.items():
            path = self.args.output/(name+".csv")
            print(write_table(table, path), path)
            outputs[name] = digest(path)
        save(self.args.output/(self.args.stage+".inputs.json"), dict(
            inputs=self.inputs, outputs=outputs, protocol=self.stamp, revisions=REVISIONS,
            reference="advance", independent="source", increment=REF))


def for_method(data, name):
    if name != rules.DIRECT:
        return data
    return {k: {arm: dict(row, before=row["source"]) for arm, row in item.items()}
            for k, item in data.items()}


def history(run):
    panels = read(run.check(run.args.root/"checked"/"plan.json"))["panels"]
    rows, paths = {}, {}
    bench = Path(run.cfg["bench_root"])
    for part, keys in panels.items():
        for sample in parent.manifests(run.args.root, bench, part, run.check):
            key = keys[sample["sample_id"]]
            path = run.check(bench/sample["image"])
            if digest(path) != key:
                raise ValueError("Mismatched paragraph")
            paths[key] = path
            rows[key] = dict(sample, sample_id=key)
    pilot = set(panels["sibling_blocks"].values())
    if (len(pilot), len(paths)) != (103, 876):
        raise ValueError("Incomplete history")
    table = []
    for model in MODELS:
        records = run.batch("history", model, paths)
        for subset, keys in [("development", pilot), ("other", rows.keys()-pilot), ("all", rows.keys())]:
            for arm in BASES:
                for method in TESTS:
                    stats = parent.previous.archive(rows, for_method(records, method), keys, arm, method)
                    table.append(dict(model=model, subset=subset, reference=arm, method=method, **stats))
    return dict(history=table)


def mini(run):
    pairs = upstream_pairs(run.args.upstream_root)
    scores, targets, increments = [], [], []
    for split in ("lock", "dev"):
        files = {}
        rows, cases = parent.peers.bench.roster(Path(run.cfg["bench_root"]), files, split)
        for p in files:
            run.check(Path(p))
        paths = {c.key: c.path for c in cases if c.kind == "paragraph"}
        groups = batches(rows, cases, set(), paragraphs=True)
        compared, relative = [], []
        for model in MODELS:
            data = run.batch(split, model, paths)
            for arm in BASES:
                for name in TESTS:
                    items = {k: v[arm] for k, v in for_method(data, name).items()}
                    meta = dict(split=split, model=model, reference=arm, method=name)
                    counts = parent.peers.word_totals(groups["chaos_bench_block", "paragraph"], items, name)
                    targets.append(dict(**meta, **counts))
                    reads = {k: dict(original=x["before"], spaced=x["source"], pp6=0,
                                     pred=x["results"][name]["pred"]) for k, x in items.items()}
                    for score in parent.peers.bench.summarize(groups, reads, model, pairs):
                        row = {k.replace("spaced", "source"): v for k, v in score.items()}
                        compared.append(dict(row, **meta))
                    if name == MAIN:
                        for k, v in reads.items():
                            v["original"] = v["spaced"] = items[k]["results"][REF]["pred"]
                        for score in parent.peers.bench.summarize(groups, reads, model, pairs):
                            row = {k: v for k, v in score.items() if "spaced" not in k}
                            relative.append(dict(row, **meta))
        scores.extend(adjusted(compared, 24*len(TESTS)))
        increments.extend(adjusted(relative, 24))
    return dict(scores=scores, targets=targets, increment=increments)


def transcript(item, method):
    return item[method] if method in ("source", "before") else item["results"][method]["pred"]


def crossed(run):
    swap = parent.peers.swap
    files = {}
    samples = swap.roster(Path(run.cfg["bench_root"]), run.args.root/"repeated-spelling", True, files)
    for path in files:
        run.check(Path(path))
    paths = {p.stem: p for row in samples for p in row["paths"].values()}
    if len(paths) != 120:
        raise ValueError("Missing pairs")
    rows, tests = [], []
    for model in MODELS:
        data = run.batch("crossed", model, paths)
        for base in BASES:
            metrics = {}
            for name in ("source", "before", *TESTS):
                results, total = [], Counter()
                for sample in samples:
                    texts = {k: transcript(data[p.stem][base], name) for k, p in sample["paths"].items()}
                    results.append(swap.scoring.indicators(sample, texts))
                    total.update(results[-1])
                rows.append(dict(model=model, base=base, method=name, **total))
                metrics[name] = results
            for ref in ("source", REF):
                for metric in swap.scoring.ENDPOINTS:
                    d = [x[metric]-y[metric] for x, y in zip(metrics[MAIN], metrics[ref], strict=True)]
                    tests.append(dict(model=model, base=base, reference=ref, metric=metric,
                                      n=len(d), wins=d.count(1), losses=d.count(-1), net=sum(d), exact=exchange(d)))
    return dict(crossed=rows, tests=list(adjusted(tests, 24)))


def printed(run):
    trial = parent.trial
    fixed = run.args.stage == "fixed"
    options = Namespace(root=run.args.root/"printed-pairs", fixed=fixed)
    samples = trial.load_observations(options, run.inputs)
    paths = {s["id"]: {k: Path(p) for k, p in s["paths"].items()} for s in samples}
    rows, tests = [], []
    for name in trial.scoring.FORMS if fixed else MODELS:
        data = run.batch(run.args.stage, name, paths, paired=True)
        records = []
        for sample in samples:
            pair = data[sample["id"]]
            metrics = {}
            for method in ("source", "before", *TESTS):
                texts = {k: transcript(row, method) for k, row in pair.items()}
                metrics[method] = trial.scoring.indicators(sample["record"], texts)
            records.append((sample["page"], sample["face"], metrics))
        for face in ["all", "other", *sorted({s["face"] for s in samples})]:
            selected = [(i, d) for i, f, d in records
                        if face in ("all", f) or (face == "other" and f != trial.scoring.REFERENCE)]
            for method in ("source", "before", *TESTS):
                count = Counter()
                for _, d in selected:
                    count.update(d[method])
                rows.append(dict(model=name, font=face, method=method, **count,
                                 cer=count["edits"]/count["chars"]))
            if not fixed and face in ("all", "other"):
                for reference in ("source", REF):
                    effects = [(i, dict(raw=d[reference], word_fit=d[MAIN])) for i, d in selected]
                    for metric in ("track", "normal"):
                        result = trial.scoring.group_effect(effects, metric)
                        tests.append(dict(model=name, font=face, reference=reference, **result))
    result = {run.args.stage: rows}
    if not fixed:
        result["printed-tests"] = list(adjusted(tests, 24))
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument("--root", type=Path, default=Path("runs/evidence"))
    parser.add_argument("--output", type=Path, default=Path("runs/evidence/word-residual"))
    parser.add_argument("--font", type=Path, required=True)
    parser.add_argument("--alternative", type=Path, required=True)
    parser.add_argument("--cached", action="store_true")
    parser.add_argument("--upstream-root", type=Path, default=Path("runs/tri_audit/dataset_scores"))
    stages = dict(history=history, mini=mini, crossed=crossed, fixed=printed, live=printed)
    parser.add_argument("--stage", choices=stages, required=True)
    args = parser.parse_args()
    runner = Audit(args, load_config(args.config))
    runner.publish(stages[args.stage](runner))

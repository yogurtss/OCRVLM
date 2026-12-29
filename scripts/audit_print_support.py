#!/usr/bin/env python3
"""Apply the identical print support test across archived blocks and paired images."""

from argparse import ArgumentParser, Namespace
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

import audit_registered as earlier
from audit_checked_mini import adjusted
from audit_glyph_neighbors import tokenizers
from audit_matched_letters import BASES
from benchmark_frozen_mini import fingerprint
from probe_spaced_blocks import memo
import read_print_support as app
from run_hncd_config import load_config
from ocr_mech.config import digest, read, save
from ocr_mech.metrics import print_context, target_spelling
from ocr_mech.metrics.behavior import distance
from ocr_mech.metrics.paired_blocks import exchange
from ocr_mech.report.evidence_tables import MODELS, write_table


rules = app.rules
RAW, REF, MAIN = "source", "residual", rules.MAIN
METHODS = (RAW, REF, *rules.METHODS)


def pinned(folder, note, inputs):
    path = folder/note
    inputs[str(path)] = digest(path)
    receipt = read(path)
    for p, h in receipt["inputs"].items():
        if h != digest(p) or inputs.setdefault(p, h) != h:
            raise ValueError(f"Different source file at {p}")
    for k, h in receipt["outputs"].items():
        t = folder/(k+".csv")
        if digest(t) != h or inputs.setdefault(str(t), h) != h:
            raise ValueError("Original summary changed")


class Study:
    def __init__(self, args):
        self.args = args
        self.cfg = load_config(args.config)
        self.inputs = {}
        self.old = args.root/"word-residual"
        context = args.stage == "context"
        if context:
            self.old = args.root/"print-context"
        pinned(self.old, "inputs.json" if context else args.stage+".inputs.json", self.inputs)
        for p in (args.font, args.alternative, args.config):
            self.verified(p)
        deps = (app, app.prior, rules, rules.print_alignment, rules.registered_edit, rules.word_residual,
                rules.letters, rules.glyph_neighbors, earlier, target_spelling, print_context,
                earlier.trial.scoring, earlier.peers.swap.scoring)
        code = {str(p): digest(p) for p in (args.font, args.alternative, args.config, __file__,
                                            *(m.__file__ for m in deps))}
        self.inputs.update(code)
        self.stamp = fingerprint(dict(code=code, fonts=[str(args.font), str(args.alternative)]))
        self.engine = rules.registered_edit.Registered([args.font, args.alternative])

    def verified(self, path):
        if digest(path) != self.inputs[str(path)]:
            raise ValueError(f"Changed file {path}")
        return path

    def assess(self, path, source, previous, tokenizer, limit):
        identity = dict(stamp=self.stamp, image=self.inputs[str(path)], source=source, previous=previous)
        key = fingerprint(identity)
        log = self.args.output/"observations"/key[:2]/(key+".json")

        def inspect():
            with Image.open(path) as im:
                return rules.evidence(im, source, previous, self.engine)

        evidence = memo(log, identity, inspect, self.args, self.inputs) if source != previous else []
        outputs = {RAW: source, REF: previous}
        refused = []
        for method in rules.METHODS:
            notes = rules.select(source, previous, evidence, method)
            outcome = app.apply(source, notes, tokenizer, limit)
            outputs[method] = outcome["pred"]
            if outcome["refused"]:
                refused.append(method)
        return dict(results=outputs, observation=key if evidence else None, refused=refused)

    def batch(self, model, paths, paired=False):
        stage = self.args.stage
        old = read(self.verified(self.old/stage/(model+".json")))
        if old.keys() != paths.keys():
            raise ValueError("Unexpected observations")
        engine = (earlier.Characters(), 512) if stage == "fixed" else tokenizers(self.cfg, model)
        records = {}
        for i, (k, item) in enumerate(old.items(), 1):
            sources = paths[k] if paired else dict.fromkeys(BASES, paths[k])
            if item.keys() != sources.keys():
                raise ValueError("Missing print source")
            records[k] = {
                name: self.assess(self.verified(sources[name]), v["source"], v["results"][REF]["pred"], *engine)
                for name, v in item.items()
            }
            if i % 100 == 0 or i == len(old):
                print(stage, model, i, "of", len(old), flush=True)
        self.keep(model, records)
        return records

    def keep(self, model, records):
        path = self.args.output/self.args.stage/(model+".json")
        save(path, records)
        self.inputs[str(path)] = digest(path)

    def publish(self, tables):
        outputs = {}
        for label, table in tables.items():
            path = self.args.output/(label+".csv")
            print(write_table(table, path), path)
            outputs[label] = digest(path)
        save(self.args.output/(self.args.stage+".inputs.json"),
             dict(inputs=self.inputs, outputs=outputs, stamp=self.stamp, stage=self.args.stage))


def history(run):
    root, bench = run.args.root, Path(run.cfg["bench_root"])
    plan = read(run.verified(root/"checked"/"plan.json"))
    rows, files = {}, {}
    for part, ids in plan["panels"].items():
        for row in earlier.manifests(root, bench, part, run.verified):
            k = ids[row["sample_id"]]
            p = run.verified(bench/row["image"])
            if digest(p) != k:
                raise ValueError("Unexpected image")
            rows[k], files[k] = row, p
    if len(files) != 876:
        raise ValueError("Missing evidence history")
    counts = []
    for model in MODELS:
        data = run.batch(model, files)
        for base in BASES:
            for method in METHODS:
                z = Counter(n=0, edited=0, refused=0, targets=0, whole=0, official=0, labeled=0,
                            full=0, full_changes=0, better=0, worse=0, saved=0)
                for k, row in rows.items():
                    record = data[k][base]
                    original, text = [record["results"][m] for m in (RAW, method)]
                    z.update(n=1, refused=method in record["refused"], edited=len(rules.edits(original, text)))
                    if row["source"] == "chaos_bench_block":
                        z.update(labeled=1)
                        for span in row["spans"]:
                            target = span["visible"]
                            z.update(official=target in text)
                            if target != span["prior"]:
                                z.update(targets=1, whole=bool(target_spelling.occurrences(text, target)))
                    else:
                        gain = distance(original, row["gt"])-distance(text, row["gt"]) if original != text else 0
                        z.update(full=1, full_changes=original != text, better=gain > 0, worse=gain < 0, saved=gain)
                counts.append(dict(model=model, base=base, method=method, **z))
    return dict(history=counts)


def crossed(run):
    swap = earlier.peers.swap
    files = {}
    samples = swap.roster(Path(run.cfg["bench_root"]), run.args.root/"repeated-spelling", True, files)
    for name in files:
        run.verified(Path(name))
    paths = {p.stem: p for s in samples for p in s["paths"].values()}
    if len(paths) != 120:
        raise ValueError("Incomplete spelling swap")
    counts, tests = [], []
    for m in MODELS:
        data = run.batch(m, paths)
        for base in BASES:
            scores = {}
            for method in METHODS:
                values, total = [], Counter()
                for sample in samples:
                    texts = {v: data[p.stem][base]["results"][method] for v, p in sample["paths"].items()}
                    values.append(swap.scoring.indicators(sample, texts))
                    total.update(values[-1])
                counts.append(dict(model=m, base=base, method=method, **total))
                scores[method] = values
            for ref in (RAW, REF):
                for metric in swap.scoring.ENDPOINTS:
                    d = [a[metric]-b[metric] for a, b in zip(scores[MAIN], scores[ref], strict=True)]
                    tests.append(dict(model=m, base=base, reference=ref, metric=metric, n=len(d),
                                      wins=d.count(1), losses=d.count(-1), net=sum(d), exact=exchange(d)))
    return dict(crossed=counts, tests=adjusted(tests, 24))


def context_batch(run, model, samples):
    records = {}
    reader = tokenizers(run.cfg, model)
    stamp = digest(run.verified(run.old/model/"settings.json"))
    for i, s in enumerate(samples):
        pair = {}
        for f, name in s["paths"].items():
            path = run.verified(Path(name))
            obs = read(run.verified(run.old/model/(path.stem+".json")))
            if (obs["identity"] != dict(config=stamp, image=digest(path))
                    or obs["digest"] != fingerprint(obs["result"]) or obs["result"]["pp6"]):
                raise ValueError("Unmatched raw transcript")
            raw = obs["result"]["texts"]
            pair[f] = run.assess(path, raw["raw"], raw[REF], *reader)
        records[str(i)] = pair
        if (i+1) % 40 == 0:
            print("context", model, i+1, "of", len(samples), flush=True)
    run.keep(model, records)
    return records


def paired_effects(metrics, model, n):
    """Use one sign for each sentence across repeated fonts, sizes and layouts."""
    for reference in (RAW, REF):
        for metric in ("track", "normal", "edits"):
            scale = -1 if metric == "edits" else 1
            net = Counter()
            for i, methods in metrics:
                net[i] += scale*(int(methods[MAIN][metric])-int(methods[reference][metric]))
            if len(net) != n:
                raise ValueError("Incomplete word pair")
            a = list(net.values())
            yield dict(model=model, reference=reference, metric=metric, n=n, wins=sum(x > 0 for x in a),
                       losses=sum(x < 0 for x in a), net=sum(a), exact=exchange(a))


def printed(run):
    stage = run.args.stage
    context = stage == "context"
    if context:
        design = read(run.verified(run.old/"design.json"))
    else:
        opts = Namespace(root=run.args.root/"printed-pairs", fixed=stage == "fixed")
        design = earlier.trial.load_observations(opts, run.inputs)
    if len(design) != 240:
        raise ValueError("Need all paired images")
    summary, tests = [], []
    models = earlier.trial.scoring.FORMS if stage == "fixed" else MODELS
    for m in models:
        if context:
            data = context_batch(run, m, design)
        else:
            files = {s["id"]: {f: Path(p) for f, p in s["paths"].items()} for s in design}
            data = run.batch(m, files, True)
        results = defaultdict(Counter)
        cases = []
        for i, s in enumerate(design):
            pair = data[str(i) if context else s["id"]]
            face = s["record"]["face"] if context else s["face"]
            sizes = ("all", str(s["size"])) if context else ("all",)
            layouts = ("all", s["mode"] if context else s["render"])
            values = {}
            for method in METHODS:
                texts = {k: r["results"][method] for k, r in pair.items()}
                if context:
                    count = print_context.indicators(s["record"], s["mode"], texts)
                else:
                    count = earlier.trial.scoring.indicators(s["record"], texts)
                values[method] = count
                for f in ("all", face):
                    for h in sizes:
                        for k in layouts:
                            results[f, h, k, method].update(count)
            cases.append((s["page"], values))
        for (f, h, k, method), count in sorted(results.items()):
            summary.append(dict(model=m, font=f, size=h, layout=k, method=method,
                                **count, cer=count["edits"]/count["chars"]))
        tests.extend(paired_effects(cases, m, 24 if context else 20))
    return {stage: summary, stage+"-tests": adjusted(tests, 6*len(models))}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/print-support"))
    cli.add_argument("--font", type=Path, required=True)
    cli.add_argument("--alternative", type=Path, required=True)
    cli.add_argument("--cached", action="store_true")
    stages = dict(history=history, crossed=crossed, fixed=printed, live=printed, context=printed)
    cli.add_argument("--stage", choices=stages, required=True)
    opts = cli.parse_args()
    run = Study(opts)
    run.publish(stages[opts.stage](run))

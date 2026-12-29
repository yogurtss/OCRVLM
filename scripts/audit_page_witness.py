#!/usr/bin/env python3
"""Audit when a direct page witness can restore an edit vetoed by a different font."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import audit_font_check as earlier
from benchmark_frozen_mini import fingerprint
import read_page_witness as app
from run_hncd_config import load_config
from ocr_mech.config import digest, read, save
from ocr_mech.metrics import print_transfer as transfer
from ocr_mech.metrics.paired_blocks import exchange
from ocr_mech.report.evidence_tables import MODELS, write_table


BASE, FONT, MAIN = earlier.REF, earlier.MAIN, app.MAIN
ARMS = ("source", BASE, FONT, *app.THRESHOLDS)
OLD = ("history", "context", "fixed", "live", "crossed", "mini")


class Replay:
    def __init__(self, args):
        self.args = args
        self.folder = args.root/"font-check"
        self.cfg = load_config(args.config)
        self.inputs = {str(p): digest(p) for p in (args.config, __file__, earlier.__file__, app.__file__,
                                                   transfer.__file__)}
        self.summary = []
        self.records = {}

    def verified(self, path):
        if digest(path) != self.inputs[str(path)]:
            raise ValueError("Changed observations")
        return read(path)

    def evidence(self, root, obs):
        key = obs["observation"]
        page = self.verified(root/"observations"/key[:2]/(key+".json"))
        if fingerprint(page["identity"]) != key or fingerprint(page["result"]) != page["digest"]:
            raise ValueError("Inconsistent registration")
        return page

    def decide(self, current, previous, tokenizer, limit, engine=None):
        texts = current["results"]
        values = {k: texts[k] for k in ARMS[:3]}
        approved = texts[BASE]
        if approved == texts[FONT]:
            # No veto, hence the additional protection cannot affect any of the accepted characters.
            return dict(texts=dict(values, **dict.fromkeys(app.THRESHOLDS, approved)))
        source = texts["source"]
        observation = self.evidence(self.folder, current)
        match = observation["identity"]
        notes = observation["result"]
        if engine is None:
            earlier_edits = self.evidence(previous[0], previous[1])
            edits = earlier.prior.rules.select(source, previous[1]["results"]["residual"], earlier_edits["result"])
        else:
            p = Path(previous)
            old = engine.old/engine.model/(p.stem+".json")
            raw = self.verified(old)["result"]["texts"]
            v = dict(results=dict(source=raw["raw"], support=raw["support"], residual=raw["residual"]))
            edits = engine.previous_edits(p, v, tokenizer, limit)
        if match["sites"] != fingerprint(edits) or match["source"] != source or match["previous"] != approved:
            raise ValueError("Contradictory word comparisons")
        replay = app.previous.support.apply(source, app.previous.rules.select(source, approved, notes),
                                            tokenizer, limit)
        if replay["pred"] != texts[FONT]:
            raise ValueError("Font replay failed")
        refused = []
        for method in app.THRESHOLDS:
            choice = app.select(source, approved, edits, notes, method)
            result = app.previous.support.apply(source, choice, tokenizer, limit)
            if result["refused"]:
                refused.append(method)
            values[method] = result["pred"]
        return dict(texts=values, observation=current["observation"], sites=edits, refused=refused)

    def register(self, split, m, samples):
        key = split+"/"+m
        if key in self.records:
            raise ValueError("Repeated recording")
        self.records[key] = samples
        for policy in app.THRESHOLDS:
            for arm in sorted({arm for sample in samples.values() for arm in sample}):
                z = Counter(n=0, differs_from_support=0, differs_from_font=0, restored=0, refused=0)
                for sample in samples.values():
                    if arm not in sample:
                        continue
                    row = sample[arm]
                    x = row["texts"]
                    z.update(n=1, differs_from_support=x[policy] != x[BASE], differs_from_font=x[policy] != x[FONT],
                             restored=len(earlier.prior.rules.edits(x[FONT], x[policy])),
                             refused=policy in row.get("refused", []))
                self.summary.append(dict(split=split, model=m, base=arm, method=policy, **z))

    def prior(self, stage):
        earlier.prior.pinned(self.folder, stage+".inputs.json", self.inputs)
        mini = stage == "mini"
        parent = self.args.root/("final-audit" if mini else "print-support")
        for split in (("lock", "dev") if mini else [stage]):
            for m in (transfer.pair.FORMS if split == "fixed" else MODELS):
                old = self.verified(parent/split/(m+".json"))
                now = self.verified(self.folder/split/(m+".json"))
                if old.keys() != now.keys():
                    raise ValueError("Missing transcripts")
                tokenizer = earlier.tokenizers(self.cfg, m) if m in MODELS else (earlier.prior.earlier.Characters(), 512)
                data = {}
                for key, sample in now.items():
                    prev = old[key]
                    if mini:
                        if not sample["review"]:
                            if prev["review"] or any(sample["texts"][FONT+"_"+u] != prev["texts"]["support_"+u]
                                                     for u in ("single", "checked")):
                                raise ValueError("Non-paragraph changed")
                            continue
                        sample, prev = sample["review"], prev["review"]
                    if sample.keys() != prev.keys():
                        raise ValueError("Unpaired word observations")
                    data[key] = {}
                    for arm, obs in sample.items():
                        if prev[arm]["results"][BASE] != obs["results"][BASE]:
                            raise ValueError("Different earlier spelling")
                        data[key][arm] = self.decide(obs, (parent, prev[arm]), *tokenizer)
                self.register(split, m, data)
            print(split, "done", flush=True)

    def new(self):
        stage = self.args.stage
        engine = earlier.Study(self.args)
        earlier.prior.pinned(self.folder, stage+".inputs.json", self.inputs)
        for path, sha in engine.inputs.items():
            if self.inputs.get(path) != sha:
                raise ValueError("Different font comparison inputs")
        samples = self.verified(engine.old/"design.json")
        scores, tests = [], []
        for m in MODELS:
            engine.model = m
            now = self.verified(self.folder/stage/(m+".json"))
            if {p for r in samples for form in r["paths"].values() for p in form.values()} != now.keys():
                raise ValueError("Unpaired pictures")
            tokenizer = earlier.tokenizers(self.cfg, m)
            data = {k: {"original": self.decide(v, k, *tokenizer, engine)} for k, v in now.items()}
            self.register(stage, m, data)
            agg = defaultdict(Counter)
            full = defaultdict(Counter)
            for s in samples:
                row = s["record"]
                for method in ARMS:
                    texts = {(k, c): data[p]["original"]["texts"][method]
                             for k, views in s["paths"].items() for c, p in views.items()}
                    details, repeats = transfer.outcomes(row, texts)
                    counts = Counter()
                    for c in transfer.VALID:
                        counts.update(details[c])
                    for metric in ("swap", "all_four", "regular"):
                        counts[metric] = repeats[metric]
                    for face in ("all", s["face"]):
                        agg[face, method].update(counts)
                    full[s["page"], method].update(counts)
            for (face, method), z in sorted(agg.items()):
                scores.append(dict(model=m, font=face, method=method, **z, cer=z["edits"]/z["chars"]))
            for ref in ("source", BASE, FONT):
                for metric in ("track", "normal", "edits", "swap"):
                    sign = -1 if metric == "edits" else 1
                    d = [sign*(full[i, MAIN][metric]-full[i, ref][metric]) for i in range(24)]
                    tests.append(dict(model=m, reference=ref, metric=metric, n=24, wins=sum(x > 0 for x in d),
                                      losses=sum(x < 0 for x in d), net=sum(d), exact=exchange(d)))
            print(stage, m, "done", flush=True)
        return {"scores": scores, "tests": list(earlier.adjusted(tests, 36))}

    def run(self):
        tables = {}
        if self.args.stage == "previous":
            for stage in OLD:
                self.prior(stage)
        else:
            tables = self.new()
        tables["audit"] = self.summary
        outputs = {}
        folder = self.args.output/self.args.stage
        for key, data in self.records.items():
            path = folder/(key+".json")
            save(path, data)
            self.inputs[str(path)] = digest(path)
        for name, data in tables.items():
            p = folder/(name+".csv")
            print(write_table(data, p), p)
            outputs[name] = digest(p)
        save(folder/"inputs.json", dict(inputs=self.inputs, outputs=outputs))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/page-witness"))
    cli.add_argument("--references", type=Path, nargs=4, required=True)
    cli.add_argument("--stage", choices=("previous", "transfer", "extra"), required=True)
    Replay(cli.parse_args()).run()

#!/usr/bin/env python3
"""Distinguish a visual stop signal from a short answer or an independent length estimate."""

from argparse import ArgumentParser
from collections import Counter
import csv
from pathlib import Path

from transformers import AutoTokenizer

import audit_boundary_decoding as prior
from run_hncd_config import load_config
from ocr_mech.config import digest, read, save
from ocr_mech.data import natural_edges
from ocr_mech.metrics import boundary_policy, stopping_lengths
from ocr_mech.metrics.behavior import distance
from ocr_mech.metrics.dataset_scores import paired_ci
from ocr_mech.metrics.paired_blocks import exchange, holm
from ocr_mech.report.evidence_tables import MODELS, write_table


HISTORIES = {"original": "stop", "first": "first_stop"}


def shortened(name, short, base):
    if name == "ids" and short["ids"] != base["ids"][:len(short["ids"])]:
        raise ValueError("Not an ID prefix")
    return len(short[name]), len(base[name])


def records(cases, start, tok):
    """These prefixes are fixed by observed token streams. Labels are used only to score."""
    for row, readings, _, _ in cases:
        boundary_policy.check(readings)
        before = readings[start]
        stop = readings[HISTORIES[start]]
        alone = readings["isolated"]
        for item in (before, stop, alone):
            if tok.decode(item["ids"], skip_special_tokens=True) != item["pred"]:
                raise ValueError("Decoder mismatch")
        yield dict(group=row["group_id"], gt=row["gt"], before=before, after=stop, isolated=alone)


def ablations(samples, key, decode):
    """Free masked generation supplies only a length. It cannot extend a main stream."""
    out = []
    for item in samples:
        final, original = item["after"], item["before"]
        text, seq = original["pred"], original[key]
        size = len(item["isolated"][key])
        k, n = shortened(key, final, original)
        count = min(size, n)
        guess = decode(seq[:count])
        out.append(dict(
            group=item["group"], gt=item["gt"], length=n, observed=k,
            offered=size, taken=count, free=guess, sync=final["pred"],
            full=text, seq=seq, fixed=final[key] != seq[:k],
        ))
    return out


def diagnostic(units):
    """Gain is positive when the same-history watcher makes fewer raw errors."""
    before, after, gains = [], [], Counter()
    counts = Counter()
    for u in units:
        n, g, gt = len(u["gt"]), u["group"], u["gt"]
        a, b = (distance(gt, u[m]) for m in ("free", "sync"))
        before.append((g, a, n))
        after.append((g, b, n))
        gains[g] += a-b
        counts.update(
            chars=n, base_edits=distance(gt, u["full"]), free_edits=a, sync_edits=b,
            base_size=u["length"], free_size=u["taken"], sync_size=u["observed"],
            free_cut=u["taken"] < u["length"], sync_cut=u["observed"] < u["length"],
            earlier=u["observed"] < u["taken"], later=u["observed"] > u["taken"],
            equal=u["observed"] == u["taken"], same_text=u["sync"] == u["free"],
            wins=b < a, losses=a < b, rescued=b == 0 and a != 0, harmed=a == 0 and b != 0,
            refused_extension=u["offered"] > u["length"], fixed=u["fixed"],
        )
    lo, hi = paired_ci(after, before)
    return dict(n=len(units), groups=len(gains), **counts, gain=sum(gains.values())/counts["chars"],
                low=lo, high=hi, p=float(exchange(gains.values())))


def control(units, decode, trimmed):
    """Expected metrics over the entire conditional support, counting ties with multiplicity."""
    lengths = [r["length"] for r in units]
    cuts = [r["observed"] for r in units]
    fixed = [r["fixed"] for r in units]
    options = stopping_lengths.matched(lengths, cuts, trimmed=trimmed, fixed=fixed)
    total, scores = Counter(), Counter()
    for row, weights in zip(units, options, strict=True):
        correct = row["gt"]
        edits = distance(correct, row["sync"])
        total.update(
            n=1, chars=len(correct), movable=len(weights) > 1, assigned=row["observed"],
            frozen=row["fixed"], sync_edits=edits, sync_exact=edits == 0, sync_cut=row["observed"] < row["length"],
        )
        for k, mass in weights.items():
            trial = row["sync"] if row["fixed"] else decode(row["seq"][:k])
            if k == row["observed"] and trial != row["sync"]:
                raise ValueError("Identity assignment differs")
            count = distance(correct, trial)
            scores.update(
                expected_size=k*mass, expected_cut=(k < row["length"])*mass,
                expected_edits=count*mass, expected_exact=(count == 0)*mass,
                expected_different=(trial != row["sync"])*mass,
                expected_broken=("\ufffd" in trial)*mass,
                expected_wins=(count > edits)*mass, expected_losses=(count < edits)*mass,
            )
    if scores["expected_size"] != total["assigned"]:
        raise ValueError("Changed total output length")
    if trimmed and scores["expected_cut"] != total["sync_cut"]:
        raise ValueError("Lost matching on shortened rows")
    gain = (scores["expected_edits"]-total["sync_edits"]) / total["chars"]
    return dict(trimmed=int(trimmed), **total, **{k: float(v) for k, v in scores.items()},
                exact_edits=str(scores["expected_edits"]), gain=float(gain))


def run(args):
    cfg = load_config(args.config)
    args.decisions = args.root/"decisions"
    reference = args.decisions/"effects.csv"
    report = reference.with_suffix(".inputs.json")
    files = (args.config, reference, report, __file__, prior.__file__, stopping_lengths.__file__)
    inputs = {str(p): digest(p) for p in files}
    source = read(report)
    if source["output_sha256"] != inputs[str(reference)]:
        raise ValueError("Changed boundary outcomes")
    with reference.open(encoding="utf8") as fp:
        verify = {(v["suite"], v["model"], v["method"]): v
                  for v in csv.DictReader(fp) if v["reference"] == "original"}
    direct, controls = [], []
    for suite in prior.MATRICES:
        _, selected = natural_edges.eligible(suite, args.bench, args.root/"alignment", args.locks)
        for model in MODELS:
            cases = list(prior.collect(args, model, suite, selected, source["inputs"], inputs))
            tok = AutoTokenizer.from_pretrained(cfg["models"][model]["path"], local_files_only=True)
            for start, name in HISTORIES.items():
                samples = list(records(cases, start, tok))
                for unit in ("ids", "pred"):
                    how = "ids" if unit == "ids" else "codepoints"

                    def decode(values):
                        if isinstance(values, str):
                            return values
                        return tok.decode(values, skip_special_tokens=True)

                    meta = dict(suite=suite, model=model, start=start, unit=how)
                    rows = ablations(samples, unit, decode)
                    t = diagnostic(rows)
                    for method, field in [(start, "base_edits"), (name, "sync_edits")]:
                        old = verify[suite, model, method]
                        if any(int(old[k]) != t[k] for k in ("n", "chars", "groups")) or (
                            t[field] != int(old["edits"])
                        ):
                            raise ValueError("Endpoint disagrees with published trajectory")
                    direct.append(dict(**meta, **t))
                    for flag in (False, True):
                        controls.append(dict(**meta, **control(rows, decode, flag)))
            print(suite, model, len(cases), flush=True)
    if len(direct) != 36 or len(controls) != 72:
        raise ValueError("Missing endpoint")
    for r, q in zip(direct, holm([r["p"] for r in direct]), strict=True):
        r["p_holm"] = q
    outputs = {}
    for name, items in (("length", direct), ("matched", controls)):
        path = args.output/(name+".csv")
        print(write_table(items, path), path)
        outputs[str(path)] = digest(path)
    save(args.output/"inputs.json", dict(inputs=inputs, outputs=outputs))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--bench", type=Path, default=Path("data/benchmarks"))
    cli.add_argument("--locks", type=Path, default=Path("configs/datasets"))
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/stopping-lengths"))
    run(cli.parse_args())

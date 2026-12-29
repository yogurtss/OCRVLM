#!/usr/bin/env python3
"""Post-hoc paired tests on suffix effects. Exchange entire two-pair groups together."""

from argparse import ArgumentParser
from bisect import bisect_right
from collections import defaultdict
from fractions import Fraction
from math import lcm
from pathlib import Path

from probe_future_context import record, signature
from run_hncd_config import load_config
from ocr_mech.config import digest, read, save
from ocr_mech.data.future_context import LOCK, SOURCE, items
from ocr_mech.metrics.future_context import BINS, analyze
from ocr_mech.metrics.paired_blocks import holm
from ocr_mech.report.evidence_tables import MODELS, write_table


def sign_test(values):
    """Exact two-sided sign-flip tail for sums of up to 24 paired group differences."""
    if not values or len(values) > 24:
        raise ValueError("Expected one to 24 source groups")
    groups = [Fraction(x) for x in values]
    scale = lcm(*(x.denominator for x in groups))
    weights = [abs(int(x * scale)) for x in groups if x]
    observed = abs(int(sum(groups) * scale))
    if not observed:
        return Fraction(1)
    limit = (sum(weights) - observed) // 2
    mid = len(weights) // 2

    def sums(numbers):
        options = [0]
        for x in numbers:
            options += [v + x for v in options]
        return options

    right = sorted(sums(weights[mid:]))
    lower = sum(bisect_right(right, limit - x) for x in sums(weights[:mid]))
    return Fraction(2 * lower, 2 ** len(weights))


def contrasts(values):
    for condition in BINS:
        for control in ("other", "mirror"):
            yield condition, control, values[condition, "first", "effect_minus_" + control]
        if condition in ("clear", "faint"):
            yield condition, "free_gap", values[condition, "greedy", "match_minus_conflict"]
        else:
            yield condition, "free_switch", (
                values[condition, "greedy", "switch"] - values[condition, "greedy", "reverse_switch"]
            )
        if condition != "clear":
            yield condition, "vs_clear", (
                values[condition, "first", "effect"] - values["clear", "first", "effect"]
            )


def summarize(cases):
    grouped = defaultdict(lambda: defaultdict(list))
    for case, obs in cases:
        values = dict(analyze(case, obs))
        for level, compare, value in contrasts(values):
            grouped[level, compare][case.group].append(Fraction(value))
    if len(cases) != 48 or len({case.key for case, _ in cases}) != 48 or len(grouped) != 15:
        raise ValueError("Require every pairing and contrast")
    for (condition, control), groups in grouped.items():
        if len(groups) != 24 or any(len(g) != 2 for g in groups.values()):
            raise ValueError("Expected 24 donor pairs")
        points = [sum(g) / 2 for g in groups.values()]
        p = sign_test(points)
        yield dict(condition=condition, control=control, groups=len(points),
                   effect=float(sum(points) / len(points)), positive=sum(v > 0 for v in points),
                   negative=sum(v < 0 for v in points), exact=p)


def run(args):
    cfg = load_config(args.config)
    previous = args.root / "inputs.json"
    if digest(SOURCE) != read(LOCK)["source"]:
        raise ValueError("Mismatched target list")
    hashes = read(previous)
    inputs = {str(k): digest(k) for k in (previous, SOURCE, LOCK, __file__, args.config)}
    rows = []
    for m in MODELS:
        spec = signature(cfg, m, args.device)
        for language in ("en", "zh"):
            cases = []
            for case in items():
                if case.language != language:
                    continue
                file = args.root / m / (case.key + ".json")
                inputs[str(file)] = digest(file)
                if hashes[str(file)] != inputs[str(file)]:
                    raise ValueError("Word-pair run has changed")
                cases.append((case, record(file, dict(spec, id=case.key))))
            rows.extend(dict(model=m, language=language, **r) for r in summarize(cases))
    raw = [r.pop("exact") for r in rows]
    for row, p, q in zip(rows, raw, holm(raw), strict=True):
        row.update(p_exact=str(p), p=float(p), p_holm=float(q))
    print(write_table(rows, args.output), "paired checks")
    save(args.output.with_suffix(".inputs.json"), dict(inputs=inputs, output=digest(args.output)))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    run(cli.parse_args())

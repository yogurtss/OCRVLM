"""Paired scoring. Only this evaluation layer sees correct spellings and their locations."""

from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

from .paired_blocks import exchange, holm
from .printed_pairs import normalize, target
from .spelling_neighbors import read_position
from .target_spelling import centered

try:
    from rapidfuzz.distance.Levenshtein import distance
except ImportError:
    from .behavior import distance


PRIMARY = ("native", "reference", "pool", "lm", "no_mask", "distant", "pp6")
MODELS = ("paddle18", "paddle16")


@lru_cache(maxsize=16384)
def errors(truth, text):
    return distance(normalize(truth), normalize(text))


def measure(row, texts, edits, notes):
    """Use every page and every annotation, including unreadable and unchanged inputs."""
    base = texts["native"]
    result = {}
    chaos = row["source"] == "chaos_bench_block"
    printed = row["source"] == "printed"
    for method, pred in texts.items():
        t = Counter(pages=1, changed=int(pred != base))
        if chaos:
            for span, hint in zip(row["spans"], notes, strict=True):
                x = span["visible"]
                before, after = x in base, x in pred
                t.update(
                    total=1,
                    hits=int(after),
                    gained=int(after and not before),
                    lost=int(before and not after),
                )
                if x == span["prior"]:
                    continue
                t.update(
                    locations=1, located=int(read_position(pred, span, hint)["stats"]["target"])
                )
                if not before and texts["pp6"].strip() and x not in texts["pp6"]:
                    t.update(joint_miss=1, recovered=int(after))
            if method in edits:
                actions = edits[method]
                t.update(
                    proposals=len(actions),
                    outside=sum(
                        not any(centered(e["box"], span["bbox_crop"]) for span in row["spans"])
                        for e in actions
                    ),
                )
        else:
            gt = row["gt"]
            a, b = errors(gt, base), errors(gt, pred)
            t.update(
                chars=len(normalize(gt)),
                errors=b,
                exact=int(b == 0),
                improved=int(b < a),
                worse=int(b > a),
                fixed=int(a > 0 and b == 0),
                spoiled=int(a == 0 and b > 0),
            )
            if printed:
                hits = []
                for hint, word, form in zip(
                    row["anchors"], row["targets"], row["mode"], strict=True
                ):
                    correct = target(pred, tuple(hint)) == word
                    before = target(base, tuple(hint)) == word
                    hits.append(correct)
                    t.update(
                        total=1,
                        hits=int(correct),
                        gained=int(correct and not before),
                        lost=int(before and not correct),
                        normal=int(form == "O"),
                        normal_hits=int(form == "O" and correct),
                        rare=int(form == "X"),
                        rare_hits=int(form == "X" and correct),
                    )
                t["both"] = int(all(hits))
        result[method] = t
    return result


def aggregate(measured, model, split):
    """Report controls separately. Never impute a full transcript for a CHAOS block."""
    totals = defaultdict(Counter)
    groups = defaultdict(set)
    methods = None
    for row, scores in measured:
        if methods is None:
            methods = scores.keys()
        if scores.keys() != methods:
            raise ValueError("Missing methods on some inputs")
        subsets = [row["source"]]
        if row["source"] == "printed":
            subsets += [
                "mode_" + row["mode"],
                "delta_" + str(row["delta"]),
                "face_" + row["face"],
                "rgb" if row["color"] else "gray",
            ]
            if "condition" in row:
                subsets.extend([row["condition"], row["condition"] + "_" + row["mode"]])
        elif row["source"] != "chaos_bench_block":
            subsets.append("controls")
        for subset in subsets:
            groups[subset].add(row["group_id"])
            for method, one in scores.items():
                totals[subset, method].update(one)
    for (subset, method), counts in totals.items():
        result = dict(
            model=model,
            split=split,
            subset=subset,
            method=method,
            groups=len(groups[subset]),
            **counts,
        )
        if counts["chars"]:
            result["cer"] = counts["errors"] / counts["chars"]
        yield result


def primary_tests(data, *, seed=20261224, draws=10000):
    """Fourteen fixed comparisons with equal resampling probability per word pair."""
    if set(data) != set(MODELS):
        raise ValueError("Both frozen readers required for primary tests")
    out = []
    for model in MODELS:
        groups = defaultdict(Counter)
        keys = set()
        for row, stats in data[model]:
            if row["split"] != "transfer" or row["sample_id"] in keys:
                raise ValueError("Expected disjoint transfer pages")
            keys.add(row["sample_id"])
            group = groups[row["group_id"]]
            group["chars"] += stats["guided"]["chars"]
            group["pages"] += 1
            for ref in PRIMARY:
                group[ref] += stats[ref]["errors"] - stats["guided"]["errors"]
        if len(groups) != 48 or any(g["pages"] != 16 for g in groups.values()):
            raise ValueError("Missing word groups or incomplete replicates")
        order = sorted(groups)
        picks = np.random.default_rng(seed).integers(0, len(order), (draws, len(order)))
        chars = np.array([groups[g]["chars"] for g in order])
        for ref in PRIMARY:
            diffs = [groups[g][ref] for g in order]
            ratios = np.array(diffs)[picks].sum(1) / chars[picks].sum(1)
            lo, hi = np.quantile(ratios, [0.025, 0.975])
            out.append(
                {
                    "model": model,
                    "reference": ref,
                    "groups": len(diffs),
                    "saved": sum(diffs),
                    "chars": int(chars.sum()),
                    "reduction": sum(diffs) / int(chars.sum()),
                    "low": float(lo),
                    "high": float(hi),
                    "wins": sum(x > 0 for x in diffs),
                    "losses": sum(x < 0 for x in diffs),
                    "p": float(exchange(diffs)),
                }
            )
    for row, corrected in zip(out, holm([v["p"] for v in out]), strict=True):
        row["p_holm"] = corrected
    return out

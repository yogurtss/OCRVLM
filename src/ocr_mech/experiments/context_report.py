"""Aggregate model outputs, paired effects and failure cases by task."""

from collections import defaultdict, Counter
import json
from pathlib import Path
import argparse

import numpy as np

from ..data.context_pairs import quartets, formula_stress
from ..metrics.context import event, formula_tokens
from ..metrics.table_teds import compute_teds


def read(path):
    data = {}
    for group in map(json.loads, path.read_text().splitlines()):
        for row, v in zip(group["rows"], group["values"], strict=True):
            assert row["id"] not in data
            data[row["id"]] = dict(**row, **v)
    return data


def report(root):
    behavior = read(root / "behavior.jsonl")
    routes = read(root / "routes.jsonl")
    rollout = read(root / "rollout.jsonl")
    matched = read(root / "matched.jsonl")
    aligned = read(root / "aligned.jsonl")
    if not (
        {k for k, r in behavior.items() if r["kind"] == "nested"}
        == matched.keys()
        == aligned.keys()
    ):
        raise ValueError("Incomplete equal-length control")
    if len(behavior) != 1152:
        raise ValueError("Expected 288 quartets")
    expected = {k for k, r in behavior.items() if r["task"] != "text"}
    if behavior.keys() != routes.keys() or expected != rollout.keys():
        raise ValueError("Incomplete behavior/probe pairing")
    groups = defaultdict(list)
    failures = []
    for k in sorted(behavior):
        r = behavior[k]
        observed = event(r, r["pred"])
        rec = dict(**r, observed=observed, probe=routes[k], rollout=rollout.get(k))
        groups[r["kind"]].append(rec)
        if k in matched:
            groups["nested_matched"].append(dict(rec, probe=matched[k], rollout=None))
            groups["nested_aligned"].append(dict(rec, probe=aligned[k], rollout=None))
        if observed != r["x"]:
            failures.append(rec)
    stats = {}
    for kind, rows in groups.items():
        stats[kind] = {}
        for label, subset in [("all", rows)] + [
            (str(v), [r for r in rows if r[f] == v])
            for f in ("split", "style", "repeat")
            for v in sorted(set(r[f] for r in rows))
        ]:
            stats[kind][label] = summary(subset)
        print(kind, stats[kind]["all"])
    (root / "summary.json").write_text(json.dumps(stats, indent=2))
    (root / "errors.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in failures)
    )
    cases = root / "cases"
    cases.mkdir(exist_ok=True)
    keys = {r["group"] for r in failures}
    for func in (quartets, formula_stress):
        for rows, images in func():
            if rows[0]["group"] in keys:
                for r, im in zip(rows, images):
                    im.save(cases / (r["id"] + ".png"))


def summary(rows):
    assert all((r["c"], r["x"]) == divmod(i % 4, 2) for i, r in enumerate(rows))
    res = {
        "n": len(rows),
        "correct": sum(r["observed"] == r["x"] for r in rows),
        "unresolved": sum(r["observed"] is None for r in rows),
        "truncated": sum(r["truncated"] for r in rows),
        "conflict_correct": sum(r["observed"] == r["x"] != r["c"] for r in rows),
    }
    probes = [r["probe"] for r in rows]
    for name in ["full", "first"]:
        m = np.array([p[name] for p in probes]).reshape(-1, 2, 2, 2)
        effects = {}
        for axis, variable in enumerate(("context", "target", "prefix"), 1):
            delta = np.diff(m, axis=axis)
            effects[variable] = [
                round(float(delta.mean()), 3),
                int(np.diff(m > 0, axis=axis).sum()),
            ]
        factual = np.array([p[name][r["c"]] for r, p in zip(rows, probes)])
        balanced = m.mean(axis=3).ravel()
        sign = np.array([2 * r["x"] - 1 for r in rows])
        effects["factual"] = int((sign * factual > 0).sum())
        effects["balanced"] = int((sign * balanced > 0).sum())
        opposite = np.array([p[name][1 - r["c"]] for r, p in zip(rows, probes)])
        effects["opposite"] = int((sign * opposite > 0).sum())
        effects["wins"] = int(((sign * factual <= 0) & (sign * balanced > 0)).sum())
        effects["losses"] = int(((sign * factual > 0) & (sign * balanced <= 0)).sum())
        res[name] = effects
    kv = [p["routes"] for p in probes if p["routes"]]
    if kv:
        res["kv_n"] = len(kv)
        res["max_replay_delta"] = max(r["max_replay_delta"] for r in kv)
        for name in ("self", "history", "intervening", "control"):
            effects = [r[name][1] - r[name][0] for r in kv if name in r]
            if effects:
                res[name] = [len(effects), round(float(np.mean(effects)), 3)]
    if rows[0]["rollout"]:
        preds = [r["rollout"]["pred"] for r in rows]
        orig = np.array([r["observed"] == r["x"] for r in rows])
        after = np.array([event(r, p) == r["x"] for r, p in zip(rows, preds)])
        res["rollout"] = {
            "correct": int(after.sum()),
            "wins": int((~orig & after).sum()),
            "losses": int((orig & ~after).sum()),
            "actions": dict(Counter(r["rollout"]["action"] for r in rows)),
        }
        if rows[0]["kind"] == "nested":
            for key, outputs in [("original", [r["pred"] for r in rows]), ("edited", preds)]:
                res["rollout"][key + "_expression"] = sum(
                    formula_tokens(p) == formula_tokens(r["gt"]) for r, p in zip(rows, outputs)
                )
        if rows[0]["task"] == "table":
            for name, outputs in [("base", [r["pred"] for r in rows]), ("edited", preds)]:
                scores = np.array([compute_teds(r["gt"], p) for r, p in zip(rows, outputs)])
                res[name] = dict(
                    teds=float(scores[:, 0].mean()),
                    structure=float(scores[:, 1].mean()),
                    perfect=int((scores[:, 1] == 1).sum()),
                )
    return res


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    report(parser.parse_args().root)

"""Score cached CEC predictions. The oracle audit is offline only."""
from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path
import re
from statistics import mean

import eval_mini_suite as mini
from ocr_mech.experiments.cec_mini import indexed, MANIFEST, ROOT
from ocr_mech.interventions.context import matched_pairs


def audit_tables(records, base):
    """Can a single candidate flip possibly improve the structure score?"""
    result = []
    tags = {k: f"<{k}>" for k in ("ecel", "ucel", "lcel", "fcel", "xcel", "nl")}
    for sid, rec in records.items():
        if rec["task"] != "table":
            continue
        pred = base[sid]["pred"]
        gt = rec["gt"]
        teds, score = mini.compute_teds(gt, pred)
        parts = re.split(r"(<[feulx]cel>|<nl>)", pred)
        pairs = list(matched_pairs(parts, tags))
        better = []
        if score < 1:
            for idx, (_, i, options) in enumerate(pairs):
                change = options[1 - options.index(parts[i])]
                alt = "".join(parts[:i] + [change] + parts[i+1:])
                new = mini.compute_teds(gt, alt)[1]
                if new > score:
                    better.append((idx, new))
        result.append(dict(sample_id=sid, teds=teds, structure=score, pairs=len(pairs),
                           better=better))
    return result


def report(version):
    out = ROOT / f"paddle{version}"
    source = Path(f"runs/oacd_mini_lockbox/paddleocr_vl{version}/baseline.jsonl")
    base = indexed(source)
    records = indexed(MANIFEST)
    print("Paddle", version)
    audit = audit_tables(records, base)
    (out / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False))
    errors = [r for r in audit if r["structure"] < 1]
    print("structure errors, covered, first repairable, any single repairable",
          len(errors), sum(bool(r["pairs"]) for r in errors),
          sum(any(i == 0 for i, _ in r["better"]) for r in errors),
          sum(bool(r["better"]) for r in errors))
    if (out / "budget.jsonl").exists():
        extended = indexed(out / "budget.jsonl")
        capped = {k for k, row in base.items() if row["task"] == "table" and row["n_tokens"] == 1024}
        if extended.keys() != capped or not all(r["same_prefix"] for r in extended.values()):
            raise ValueError("Length diagnostic has unmatched cases or prefixes")
        for i, key in enumerate(("teds", "structure")):
            scores = [extended[r["sample_id"]]["after"][i] if r["sample_id"] in extended
                      else r[key] for r in audit]
            print("budget only", key, mean(r[key] for r in audit), mean(scores))
    for method in ("baseline", "raw", "global", "cec", "text_alt", "expanded_raw", "expanded_cec"):
        path = source if method == "baseline" else out / f"{method}.jsonl"
        preds = indexed(path)
        if not records.keys() == preds.keys() == base.keys():
            raise ValueError("Incomplete predictions")
        result = mini.evaluate(MANIFEST, path, source)
        result.pop("Q4_efficiency")  # Cached predictions do not measure latency
        changes = Counter()
        formula = []
        text_cer = defaultdict(list)
        spans = Counter()
        for sid, rec in records.items():
            a, b = base[sid]["pred"], preds[sid]["pred"]
            if a != b:
                changes[rec["task"]] += 1
            if rec["task"] == "formula":
                formula.append(mini.cer(rec["gt"], b, rec["lang"]))
            if rec["task"] == "text" and not rec["quadrant"].startswith("Q1"):
                text_cer[rec["quadrant"]].append(mini.cer(rec["gt"], b, rec["lang"]))
            for sp in rec.get("spans", []):
                item = dict(rec, spans=[sp])
                diff = mini.score_q1_spans(item, b)[1] - mini.score_q1_spans(item, a)[1]
                spans[{0: "tie", 1: "win", -1: "loss"}[diff]] += 1
        result["text_cer"] = {q: mean(scores) for q, scores in text_cer.items()}
        result.update(changes=changes, formula_cer=mean(formula), span_changes=spans)
        (out / f"{method}.score.json").write_text(json.dumps(result, indent=2))
        print(method, dict(changes), dict(spans), *[
            result[key]["total"][metric] for key, metric in (
                ("Q1_faithful", "faithful"), ("Q2_normal_clear", "mean_cer"),
                ("Q3_degraded_normal", "mean_cer"), ("Q_table_teds", "mean_teds"),
                ("Q_table_teds", "mean_teds_s"))], round(mean(formula), 4), flush=True)


if __name__ == "__main__":
    mini.compute_teds = lru_cache(None)(mini.compute_teds)
    for version in (18, 16):
        report(version)

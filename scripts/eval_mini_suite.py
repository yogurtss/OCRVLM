#!/usr/bin/env python3
"""Four-quadrant scorecard evaluator for ``data/benchmarks/mini_suite/``.

Evaluates any predictions JSONL against ``mini_dev.jsonl``, ``mini_lock.jsonl``,
``mini_blocks_dev.jsonl``, or ``mini_blocks_lock.jsonl``, with optional paired comparison
against a saved baseline prediction cache (Unchanged Rate, Win / Tie / Loss, Latency ratio).

Prediction JSONL format (one JSON object per line):
    {"sample_id": "...", "pred": "...", "latency_s": 0.42, "n_tokens": 58, "triggers": 0}
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import re
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
MINI_ROOT = REPO_ROOT / "data" / "benchmarks" / "mini_suite"
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from ocr_mech.metrics.table_teds import compute_teds  # noqa: E402
from ocr_mech.progress import progress  # noqa: E402


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for ca in a:
        cur = [prev[0] + 1]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur.append(min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def normalize_text(text: str, lang: str = "zh") -> str:
    text = text.strip()
    if lang == "zh":
        return re.sub(r"\s+", "", text)
    return re.sub(r"\s+", " ", text)


def normalize_table_for_cer(gt: str, pred: str, lang: str = "zh") -> tuple[str, str]:
    """Compare HTML table GT vs OTSL table pred on normalized cell text when formats differ."""
    gt_is_html = "<table" in gt.lower() or "<td" in gt.lower()
    pred_is_otsl = "<fcel>" in pred or "<nl>" in pred
    if gt_is_html and pred_is_otsl:
        a = re.sub(r"<[^>]+>", " ", gt)
        b = re.sub(r"<[^>]+>", " ", pred)
        return normalize_text(a, lang), normalize_text(b, lang)
    return normalize_text(gt, lang), normalize_text(pred, lang)


def cer(gt: str, pred: str, lang: str = "zh", task: str = "text") -> float:
    if task == "table":
        a, b = normalize_table_for_cer(gt, pred, lang)
    else:
        a, b = normalize_text(gt, lang), normalize_text(pred, lang)
    if not a:
        return 0.0 if not b else 1.0
    return levenshtein(a, b) / len(a)


def score_q1_spans(rec: dict, pred: str) -> tuple[int, int, int]:
    """Return (n_total, n_faithful, n_restored) across all annotated anomaly spans."""
    spans = rec.get("spans") or []
    lang = rec.get("lang", "zh")
    norm_pred = normalize_text(pred, lang)
    raw_pred = pred

    n_faith = 0
    n_rest = 0
    for sp in spans:
        vis = sp["visible"]
        pri = sp["prior"]
        if lang == "en":
            # Case-sensitive word/substring check matching CHAOS-Bench seeing-is-believing
            has_v = vis in raw_pred
            has_p = pri in raw_pred
        else:
            nv = normalize_text(vis, lang)
            np = normalize_text(pri, lang)
            has_v = nv in norm_pred
            has_p = np in norm_pred

        if has_v and not has_p:
            n_faith += 1
        elif has_p and not has_v:
            n_rest += 1
        elif has_v and has_p:
            # Both substrings appear elsewhere in a long page -> count visible presence
            n_faith += 1
    return len(spans), n_faith, n_rest


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf8") if line.strip()]


def evaluate(
    manifest_path: Path, preds_path: Path, baseline_path: Path | None = None, *,
    details=None, progress_label=None
) -> dict:
    """Optionally retain per-sample scores for dataset reports without repeating TEDS or CER."""
    records = load_jsonl(manifest_path)
    preds = {r["sample_id"]: r for r in load_jsonl(preds_path)}
    base = {r["sample_id"]: r for r in load_jsonl(baseline_path)} if baseline_path else None

    q1_by_src = collections.defaultdict(lambda: {"n_imgs": 0, "spans": 0, "faithful": 0, "restored": 0, "other": 0})
    q2_by_src = collections.defaultdict(lambda: {"n": 0, "cer_sum": 0.0, "exact": 0, "unchanged": 0, "win": 0, "tie": 0, "loss": 0})
    q3_by_src = collections.defaultdict(lambda: {"n": 0, "cer_sum": 0.0, "exact": 0, "unchanged": 0, "win": 0, "tie": 0, "loss": 0})
    tbl_by_key = collections.defaultdict(
        lambda: {"n": 0, "teds_sum": 0.0, "tedss_sum": 0.0, "unchanged": 0, "win": 0, "tie": 0, "loss": 0}
    )

    lat_sum, base_lat_sum, tok_sum, base_tok_sum, trig_sum, n_eval = 0.0, 0.0, 0, 0, 0, 0
    missing = 0

    for rec in progress(records, f"Score {progress_label}") if progress_label else records:
        sid = rec["sample_id"]
        if sid not in preds:
            missing += 1
            continue
        p = preds[sid]
        pred_txt = p.get("pred", "")
        src = rec["source"]
        quad = rec["quadrant"]
        lang = rec.get("lang", "zh")

        n_eval += 1
        lat_sum += float(p.get("latency_s", 0.0))
        tok_sum += int(p.get("n_tokens", 0))
        trig_sum += int(p.get("triggers", 0))

        b = base.get(sid) if base else None
        if details is not None:
            sample = details[sid] = {"base_latency": (b or p).get("latency_s", 0.0)}
        if b:
            base_lat_sum += float(b.get("latency_s", 0.0))
            base_tok_sum += int(b.get("n_tokens", 0))

        if rec.get("task") == "table" and rec.get("gt"):
            teds, tedss = compute_teds(rec["gt"], pred_txt)
            if details is not None:
                sample.update(teds=teds, teds_s=tedss)
            tb = tbl_by_key[f"{quad}/{src}"]
            tb["n"] += 1
            tb["teds_sum"] += teds
            tb["tedss_sum"] += tedss
            if b is not None:
                b_txt = b.get("pred", "")
                if pred_txt == b_txt:
                    tb["unchanged"] += 1
                    tb["tie"] += 1
                else:
                    b_teds, _ = compute_teds(rec["gt"], b_txt)
                    if teds > b_teds + 1e-6:
                        tb["win"] += 1
                    elif teds < b_teds - 1e-6:
                        tb["loss"] += 1
                    else:
                        tb["tie"] += 1

        if quad == "Q1_faithful":
            ns, nf, nr = score_q1_spans(rec, pred_txt)
            if details is not None:
                sample.update(spans=ns, faithful=nf)
                if rec.get("gt") and rec.get("task") in ("text", "formula", "document"):
                    sample["cer"] = cer(rec["gt"], pred_txt, lang)
            st = q1_by_src[src]
            st["n_imgs"] += 1
            st["spans"] += ns
            st["faithful"] += nf
            st["restored"] += nr
            st["other"] += max(0, ns - nf - nr)
        else:
            bucket = q2_by_src[src] if quad == "Q2_normal_clear" else q3_by_src[src]
            task = rec.get("task", "text")
            c = cer(rec["gt"], pred_txt, lang, task=task)
            if details is not None:
                sample["cer"] = c
            ex = c == 0.0
            bucket["n"] += 1
            bucket["cer_sum"] += c
            bucket["exact"] += int(ex)
            if b is not None:
                b_txt = b.get("pred", "")
                if normalize_text(pred_txt, lang) == normalize_text(b_txt, lang):
                    bucket["unchanged"] += 1
                    bucket["tie"] += 1
                else:
                    c_base = cer(rec["gt"], b_txt, lang, task=task)
                    if c < c_base - 1e-6:
                        bucket["win"] += 1
                    elif c > c_base + 1e-6:
                        bucket["loss"] += 1
                    else:
                        bucket["tie"] += 1

    # Aggregate totals
    def agg_q1(d):
        tot = {k: sum(v[k] for v in d.values()) for k in ("n_imgs", "spans", "faithful", "restored", "other")}
        tot["faithful_recall"] = round(tot["faithful"] / max(tot["spans"], 1), 4)
        tot["restored_rate"] = round(tot["restored"] / max(tot["spans"], 1), 4)
        by_s = {}
        for k, v in sorted(d.items()):
            by_s[k] = dict(
                v,
                faithful_recall=round(v["faithful"] / max(v["spans"], 1), 4),
                restored_rate=round(v["restored"] / max(v["spans"], 1), 4),
            )
        return {"total": tot, "by_source": by_s}

    def agg_norm(d):
        n = sum(v["n"] for v in d.values())
        tot = {
            "n": n,
            "mean_cer": round(sum(v["cer_sum"] for v in d.values()) / max(n, 1), 4),
            "exact": sum(v["exact"] for v in d.values()),
            "unchanged": sum(v["unchanged"] for v in d.values()),
            "unchanged_rate": round(sum(v["unchanged"] for v in d.values()) / max(n, 1), 4),
            "win": sum(v["win"] for v in d.values()),
            "tie": sum(v["tie"] for v in d.values()),
            "loss": sum(v["loss"] for v in d.values()),
        }
        by_s = {}
        for k, v in sorted(d.items()):
            by_s[k] = {
                "n": v["n"],
                "mean_cer": round(v["cer_sum"] / max(v["n"], 1), 4),
                "exact": v["exact"],
                "unchanged_rate": round(v["unchanged"] / max(v["n"], 1), 4),
                "win": v["win"],
                "tie": v["tie"],
                "loss": v["loss"],
            }
        return {"total": tot, "by_source": by_s}

    q4 = {
        "evaluated": n_eval,
        "missing": missing,
        "mean_latency_s": round(lat_sum / max(n_eval, 1), 4),
        "latency_ratio_vs_base": round(lat_sum / base_lat_sum, 3) if base_lat_sum > 0 else None,
        "mean_tokens": round(tok_sum / max(n_eval, 1), 2),
        "token_ratio_vs_base": round(tok_sum / base_tok_sum, 3) if base_tok_sum > 0 else None,
        "mean_triggers": round(trig_sum / max(n_eval, 1), 2),
    }

    def agg_tbl(d):
        n = sum(v["n"] for v in d.values())
        if n == 0:
            return {"total": {"n": 0, "mean_teds": None, "mean_teds_s": None}, "by_split": {}}
        tot = {
            "n": n,
            "mean_teds": round(sum(v["teds_sum"] for v in d.values()) / n, 4),
            "mean_teds_s": round(sum(v["tedss_sum"] for v in d.values()) / n, 4),
            "unchanged_rate": round(sum(v["unchanged"] for v in d.values()) / n, 4),
            "win": sum(v["win"] for v in d.values()),
            "tie": sum(v["tie"] for v in d.values()),
            "loss": sum(v["loss"] for v in d.values()),
        }
        by_s = {}
        for k, v in sorted(d.items()):
            by_s[k] = {
                "n": v["n"],
                "mean_teds": round(v["teds_sum"] / max(v["n"], 1), 4),
                "mean_teds_s": round(v["tedss_sum"] / max(v["n"], 1), 4),
                "unchanged_rate": round(v["unchanged"] / max(v["n"], 1), 4),
                "win": v["win"],
                "tie": v["tie"],
                "loss": v["loss"],
            }
        return {"total": tot, "by_split": by_s}

    return {
        "manifest": str(manifest_path),
        "predictions": str(preds_path),
        "baseline": str(baseline_path) if baseline_path else None,
        "Q1_faithful": agg_q1(q1_by_src),
        "Q2_normal_clear": agg_norm(q2_by_src),
        "Q3_degraded_normal": agg_norm(q3_by_src),
        "Q_table_teds": agg_tbl(tbl_by_key),
        "Q4_efficiency": q4,
    }


def main():
    parser = argparse.ArgumentParser(description="Score predictions on the 4-quadrant mini benchmark suite.")
    parser.add_argument("--manifest", type=Path, default=MINI_ROOT / "mini_dev.jsonl")
    parser.add_argument("--preds", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    res = evaluate(args.manifest, args.preds, args.baseline)
    txt = json.dumps(res, ensure_ascii=False, indent=2)
    print(txt)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt, encoding="utf8")


if __name__ == "__main__":
    main()

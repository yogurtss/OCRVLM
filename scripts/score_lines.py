"""Score complete handwriting lines, annotated anomalies and fixed selector controls."""

import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from eval_mini_suite import score_q1_spans
from score_public_mini import control, focus_controls, paired, view_controls

from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.interventions import line_evidence, partition, right_context, span_fusion
from ocr_mech.metrics.faithful import transitions
from ocr_mech.metrics.public_mini import summarize


def matched(rows, records, base, mode, *, clip=5.0):
    """Within the same slice, rank one candidate per row and match the actual edit count.

    The budget uses no references. This is an offline diagnostic, not a deployable rule.
    Break ties deterministically by sample ID. The exact same rows remain in the denominator.
    """
    ids = [r["sample_id"] for r in rows]
    n = sum(records[k]["pred"] != base[k]["pred"] for k in ids)
    pool = []
    for k in ids:
        edits = records[k]["edits"]
        if not edits:
            continue

        def score(e):
            if mode == "joint":
                return e["lm"] + min(clip, min(e["ctc"]))
            if mode == "ctc":
                return min(e["ctc"])
            if mode == "lm":
                return e["lm"]
            raise ValueError(mode)

        best = max(edits, key=score)
        pool.append((-score(best), k, best["pred"]))
    changes = {k: c for _, k, c in sorted(pool)[:n]}
    if len(changes) != n:
        raise ValueError("Inconsistent proposal coverage")
    return {k: dict(base[k], pred=changes.get(k, base[k]["pred"])) for k in ids}


def probe_controls(folder, records, base, params):
    """Replay only proposals available at inference. Never consult annotation_probe.json."""
    details = read(folder / "candidate_probe.json")
    if details["manifest"] != digest(folder.parent / "manifest.jsonl") or any(
        digest(folder / (name + ".jsonl")) != value
        for name, value in details["predictions"].items()
    ):
        raise ValueError("Stale probe")
    probes = {(r["sample_id"], r["candidate"]): r for r in details["rows"]}
    if len(probes) != len(details["rows"]) or len(probes) != sum(
        len(r["edits"]) for r in records.values()
    ):
        raise ValueError("Incomplete or duplicate candidate diagnostics")
    names = (
        "split_full",
        "split_first",
        "split_both",
        "cut_late",
        "cut_dual",
        "joint_dual",
        "joint_split",
    )
    out = {n: {} for n in names}
    for k, item in records.items():
        best = {n: (params["margin"], base[k]["pred"]) for n in names}
        for e in item["edits"]:
            p = probes[k, e["pred"]]
            if "skip" in p:
                continue
            atom = p["split"] or p
            whole, first = (atom[ch]["intact"] for ch in ("full", "first"))
            a = p["full"]
            paired_credit = max(
                0.0, min(a["late_target"] - a["late_remote"], a["early_remote"] - a["early_target"])
            )
            joint = e["lm"] + min(params["clip"], min(e["ctc"]))
            values = (
                whole,
                first,
                min(whole, first),
                a["late_target"],
                e["lm"] + paired_credit,
                joint + paired_credit,
                joint + (whole - e["lm"]) / 2,
            )
            for n, score in zip(names, values, strict=True):
                if score > best[n][0]:
                    best[n] = (score, e["pred"])
        for name, (_, prediction) in best.items():
            out[name][k] = dict(item, pred=prediction)
    return out


def span_controls(records, base, margin):
    """One finite set of hypotheses, identical scores, several selection rules."""
    modes = {
        "span_whole": ("whole", margin),
        "span_whole_half": ("whole", 0.5),
        "span_whole_content": ("whole_content", margin),
        "span_half": ("robust", 0.5),
        **{
            "span_" + k: (k, margin)
            for k in (
                "original",
                "reverse",
                "first",
                "map",
                "map_content",
                "ctc",
                "vlm",
                "unprotected",
            )
        },
    }
    out = {key: {} for key in modes}
    for k, record in records.items():
        initial = base[k]["pred"]
        options = [initial]
        if record.get("scores"):
            options = span_fusion.lattice(initial, record["line_read"], record["regions"])
            if len(record["scores"]) != len(options):
                raise ValueError("Different proposal identities")
        winner = span_fusion.decide(record, margin)
        if options[winner] != record["pred"]:
            raise ValueError(f"Span replay mismatch for {k}")
        for key, (mode, threshold) in modes.items():
            selected = span_fusion.decide(record, threshold, mode)
            out[key][k] = dict(record, pred=options[selected])
    return out


def controls(methods, params, base):
    out = {}
    if "cover_lines" in methods:
        # Native-path control ends upon reaching the same character, with the
        # same line gate and EOS fallback. The input record stores both masks.
        results = {}
        for k, record in methods["cover_lines"].items():
            initial = base[k]["pred"]
            options = [initial]
            if record.get("scores"):
                options = span_fusion.lattice(initial, record["line_read"], record["regions"])
            if record["pred"] != options[record.get("selected", 0)]:
                raise ValueError(f"Character-cover replay mismatch for {k}")
            results[k] = dict(record, pred=options[record.get("native_cover", 0)])
        out["cover_native"] = results
    if "view_fusion" in methods:
        out.update(view_controls(base, methods["view_fusion"], params["view_fusion"]["margin"]))
    if "span_fusion" in methods:
        margin = params["span_fusion"]["spans"]["margin"]
        out.update(span_controls(methods["span_fusion"], base, margin))
    if "boundary_sum" in methods:
        rule = params["boundary_sum"]["line"]
        if rule["clip"] is not None or not rule["trace"]:
            raise ValueError("Expected unbounded fusion with a stopping-point trace")
        for stop in ("first", "boundary", "one_more", "lm"):
            dest = {}
            for key, item in methods["boundary_sum"].items():
                edits = [dict(e, lm=e[stop]) for e in item["edits"]]
                chosen = line_evidence.select(edits, None, rule["margin"], "unbounded")
                pred = (chosen or base[key])["pred"]
                if stop == "lm" and pred != item["pred"]:
                    raise ValueError(f"Stopping-point replay mismatch on {key}")
                dest[key] = dict(item, pred=pred)
            if stop != "lm":
                out["stop_" + stop] = dest
        if "line_evidence" in methods:
            for key, item in methods["line_evidence"].items():
                fused = methods["boundary_sum"][key]
                same = [dict(e) for e in fused["edits"]]
                for edit in same:
                    for attr in ("first", "boundary", "one_more", "divergent"):
                        edit.pop(attr)
                if same != item["edits"] or fused["line_read"] != item["line_read"]:
                    raise ValueError(f"Different candidate pools or likelihoods on {key}")
    if "right_context" in methods:
        for mode in ("both", "right", "end", "target", "displaced", "no_control", "wrong"):
            dest = {}
            for key, item in methods["right_context"].items():
                e = right_context.choose(item.get("right_edits", []), mode)
                text = (e or base[key])["pred"]
                if mode == "both" and text != item["pred"]:
                    raise ValueError("Right-context replay changed the decision")
                dest[key] = dict(item, pred=text)
            if mode != "both":
                out["flank_" + mode] = dest
        if "regional" in methods and "regional_right" in methods:
            for key, item in methods["regional_right"].items():
                expected = methods["regional"][key]["pred"]
                if expected == base[key]["pred"]:
                    expected = methods["right_context"][key]["pred"]
                if expected != item["pred"]:
                    raise ValueError(f"Unexpected second edit on {key}")
    if "regional_units" in methods:
        cfg = params["regional_units"]["line"]
        for mode in ("verified", "no_split", "length"):
            dest = {}
            for k, item in methods["regional_units"].items():
                pred = base[k]["pred"]
                if "unit" in item:
                    edit = line_evidence.select(item["edits"], 5, -math.inf, "unbounded")
                    if line_evidence.unit_score(edit, item["unit"], mode) > cfg["margin"]:
                        pred = edit["pred"]
                if mode == "verified" and pred != item["pred"]:
                    raise ValueError("Unit decision mismatch")
                dest[k] = dict(item, pred=pred)
            if mode != "verified":
                out["unit_" + mode] = dest
    if "partition" in methods:
        args = params["partition"]
        for selector in ("votes", "likelihood", "near", "placebo", "detail", "support"):
            dest = {}
            for k, item in methods["partition"].items():
                chosen = partition.pick(item["edits"], selector, args["slack"], args["clip"])
                dest[k] = dict(item, pred=(chosen or base[k])["pred"])
            out["partition_" + selector] = dest
    if "line_evidence" in methods:
        args = params["line_evidence"]
        for selector in ("direct", "lm", "ctc", "one_context", "unbounded"):
            dest = {}
            for k, item in methods["line_evidence"].items():
                if selector == "direct":
                    pred = item["line_read"] if item["line_read"] is not None else base[k]["pred"]
                else:
                    chosen = line_evidence.select(
                        item["edits"], args["clip"], args["margin"], selector
                    )
                    pred = (chosen or base[k])["pred"]
                dest[k] = dict(item, pred=pred)
            out["ctc_" + selector] = dest
        for name, margin in [("any", 0.0), ("four", math.log(4)), ("ten", math.log(10))]:
            dest = {}
            for k, item in methods["line_evidence"].items():
                chosen = line_evidence.select(item["edits"], args["clip"], margin)
                dest[k] = dict(item, pred=(chosen or base[k])["pred"])
            out["margin_" + name] = dest
    if "local_evidence" in methods:
        opts = params["local_evidence"]
        for mode in ("near", "displaced", "difference", "local"):
            dest = {}
            for k, item in methods["local_evidence"].items():
                e = line_evidence.select(item["edits"], opts["clip"], opts["margin"])
                accept = (
                    e
                    and line_evidence.checked_score(e, item.get("support"), opts["clip"], mode)
                    > opts["margin"]
                )
                pred = (e if accept else base[k])["pred"]
                if mode == "local" and item["pred"] != pred:
                    raise ValueError("Local selector replay failed")
                dest[k] = dict(item, pred=pred)
            if mode != "local":
                out["veto_" + mode] = dest
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--candidate-probe",
        action="store_true",
        help="Include mechanistic controls for automatically proposed edits",
    )
    parser.add_argument(
        "--methods", nargs="+", default=["hncd_v2_full", "bvce_c3e", "partition", "line_evidence"]
    )
    args = parser.parse_args()
    manifest = args.folder.parent / "manifest.jsonl"
    run = read(args.folder / "run.json")
    if digest(manifest) != run["manifest_sha256"]:
        raise ValueError("Manifest fingerprint mismatch")
    rows = read_rows(manifest)
    sources = {r["source"] for r in rows}
    if sources not in ({"viscgec"}, {"casia_hwdb2"}) or not all(r["gt"] for r in rows):
        raise ValueError("Expected one annotated handwriting suite")
    base = paired(args.folder / "baseline.jsonl", rows)
    methods = {s: paired(args.folder / (s + ".jsonl"), rows) for s in args.methods}
    data = {
        "manifest": digest(manifest),
        "prediction_sha256": {
            s: digest(args.folder / (s + ".jsonl")) for s in ["baseline", *args.methods]
        },
        "results": {},
    }
    systems = {"baseline": base} | methods | controls(methods, run["methods"], base)
    if args.candidate_probe:
        systems.update(
            probe_controls(
                args.folder, methods["line_evidence"], base, run["methods"]["line_evidence"]
            )
        )
        data["candidate_sha256"] = digest(args.folder / "candidate_probe.json")
    if "focus" in methods:
        systems.update(focus_controls(rows, base, methods["focus"], run["methods"]["focus"]))
    # Reference-guided upper bounds only. An oracle never enters the deployed selectors.
    available = [k for k in ("line_evidence", "partition", "focus") if k in methods]
    if "line_evidence" in methods:
        systems["ctc_oracle"] = control(rows, base, methods["line_evidence"], "oracle", 0)
        if len(available) > 1:
            data["union_pool"] = available
            union = {
                k: dict(v, edits=[e for n in available for e in methods[n][k]["edits"]])
                for k, v in base.items()
            }
            systems["union_oracle"] = control(rows, base, union, "oracle", 0)
    slices = [("all", None), ("target", "Q1_faithful"), ("ordinary", "Q3_degraded_normal")]
    field = "quadrant"
    if sources == {"casia_hwdb2"}:
        slices = [("all", None), ("target", "target"), ("simple", "simple")]
        field = "tier"
    for label, q in slices:
        if q and all(r.get("meta", {}).get("kind") == "other_gec" for r in rows):
            continue
        sub = [r for r in rows if q is None or q == r[field]]
        if not sub:
            continue
        if "line_evidence" in methods:
            for mode in ("ctc", "lm"):
                systems["matched_" + mode] = matched(sub, methods["line_evidence"], base, mode)
        if "local_evidence" in methods:
            # Compare location against simply raising the score threshold. Always use
            # the local run's actual candidates, including those vetoed by occlusion.
            for mode in ("ctc", "lm", "joint"):
                systems["local_matched_" + mode] = matched(
                    sub,
                    methods["local_evidence"],
                    base,
                    mode,
                    clip=run["methods"]["local_evidence"]["clip"],
                )
        for name, preds in systems.items():
            entry = summarize(sub, base, preds)
            if name not in methods and name != "baseline":
                for key in ("latency_ratio", "p50_s", "p95_s"):
                    entry.pop(key)
            counts = [score_q1_spans(r, preds[r["sample_id"]]["pred"]) for r in sub]
            entry["spans"], entry["faithful"], entry["restored"] = map(
                sum, zip(*counts, strict=True)
            )
            entry.update(transitions(sub, base, preds))
            data["results"].setdefault(label, {})[name] = entry
            cer = entry["metrics"]["CER"]
            print(
                label,
                name,
                entry["n"],
                round(cer["method"], 6),
                cer["wins"],
                cer["losses"],
                entry["wrong_to_correct"],
                entry["correct_to_wrong"],
                entry["faithful"],
                round(entry.get("latency_ratio", 0), 3),
            )
    save(args.folder / "line_report.json", data)


if __name__ == "__main__":
    main()

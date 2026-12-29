#!/usr/bin/env python3
"""Paired target gains, simple retention, and offline same-candidate selector controls."""

import argparse
import sys
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.interventions.factorial import FactorialConfig, select_edit
from ocr_mech.interventions.focus_replay import choose as choose_focus
from ocr_mech.interventions.selective import layout_prior
from ocr_mech.interventions.spectrum import decide
from ocr_mech.interventions.table_caption import caption_candidate
from ocr_mech.interventions.view_replay import choose_edit, detail_accept
from ocr_mech.metrics.public_mini import PRIMARY, higher, measures, paired_interval, summarize


def paired(path, rows):
    records = read_rows(path)
    by_id = {p["sample_id"]: p for p in records}
    if (
        len(by_id) != len(records)
        or len(rows) != len(records)
        or by_id.keys() != {r["sample_id"] for r in rows}
    ):
        raise ValueError(f"Require exact ID match for {path}")
    for r in rows:
        p = by_id[r["sample_id"]]
        if p["task"] != r["task"] or not isinstance(p["pred"], str):
            raise ValueError(f"Prediction mismatch for {r['sample_id']}")
    return by_id


def view_controls(base, runs, margin):
    from ocr_mech.interventions.view_fusion import replay_controls

    out = {}
    for k, record in runs.items():
        for name, pred in replay_controls(base[k]["pred"], record, margin).items():
            out.setdefault(name, {})[k] = dict(record, pred=pred)
    return out


def control(rows, base, runs, mode, margin, factorial=None):
    out = {}
    for row in rows:
        sid = row["sample_id"]
        info = runs[sid]
        choices = info["edits"]
        if mode == "oracle":
            primary = PRIMARY[row["task"]]

            def utility(c, row=row, primary=primary):
                val = measures(row["task"], row["gt"], c["pred"])[primary]
                return val if higher(primary) else -val

            best = max([base[sid], *choices], key=utility)
        elif factorial is not None:
            best = select_edit(choices, factorial, mode) or base[sid]
        else:
            best = choose_edit(choices, mode, margin) or base[sid]
        out[sid] = dict(info, pred=best["pred"])
    return out


def focus_controls(rows, base, records, params):
    """Same alternatives, targets, visual conditions and right anchors for every comparison."""
    out = {}
    for mode in (
        "raw",
        "first",
        "whole",
        "loss",
        "near",
        "wrong",
        "zoom",
        "zoom_raw",
        "zoom_wrong",
        "single",
        "oracle",
        "consistent",
    ):
        preds = {}
        for row in rows:
            k = row["sample_id"]
            data = records[k]
            if mode == "oracle":
                score = PRIMARY[row["task"]]

                def utility(e, r=row, score=score):
                    m = measures(r["task"], r["gt"], e["pred"])[score]
                    return m if higher(score) else -m

                sel = max([base[k], *data["edits"]], key=utility)
            else:
                sel = choose_focus(data["edits"], mode, params["clip"], params["margin"]) or base[k]
            if mode == "consistent" and sel["pred"] != data["pred"]:
                raise ValueError(f"Replayed local choice differs on {k}")
            preds[k] = dict(data, pred=sel["pred"])
        if mode != "consistent":
            out["focus_" + mode] = preds
    return out


def caption_controls(base, predictions):
    """Use identical full-width first rows. Test which checks actually avert a harm."""
    outputs = {mode: {} for mode in ("title_prior", "border_only", "outside_only", "inside_only")}
    for k, item in predictions.items():
        original = base[k]
        pair = caption_candidate(original["pred"]) if original["task"] == "table" else None
        a, b = item.get("agreement", (0, 0))
        decisions = dict(
            title_prior=True,
            border_only="boundary" in item,
            outside_only=a >= 2 / 3,
            inside_only=b >= 2 / 3 and b - a >= 1 / 3,
        )
        for mode, use in decisions.items():
            accept = use and pair and not original["at_limit"]
            outputs[mode][k] = dict(original, pred=pair[1] if accept else original["pred"])
    return outputs


def paired_clear(folder, rows, photo_run, methods):
    """Join paired digital captures without looking at prediction quality."""
    manifest = folder.parent / "manifest.jsonl"
    run = read(folder / "run.json")
    if digest(manifest) != run["manifest_sha256"] or any(
        run.get(k) != photo_run.get(k) for k in ("model", "runtime", "local_weights", "seed")
    ):
        raise ValueError("Different model, runtime or manifest in the clean comparison")
    clean = read_rows(manifest)
    reference = {r["sample_id"]: r for r in clean}
    mapping = {}
    for r in rows:
        sid = r["meta"]["paired_clear_block_id"]
        if sid not in reference or any(
            r[k] != reference[sid][k] for k in ("group_id", "task", "tier", "gt")
        ):
            raise ValueError("Paired digital content or document ID does not match")
        mapping[r["sample_id"]] = sid
    if len(set(mapping.values())) != len(rows):
        raise ValueError("Each screen image must have a distinct digital counterpart")
    result = {}
    for name in ["baseline", *methods]:
        if run["methods"][name] != photo_run["methods"][name]:
            raise ValueError(f"Method changed between domains: {name}")
        predictions = paired(folder / f"{name}.jsonl", clean)
        result[name] = {k: predictions[v] for k, v in mapping.items()}
    return result


def transfer(rows, base, preds, clear, name):
    """Compare the change in the primary metric on photographs and digital sources."""
    task = rows[0]["task"]
    metric = PRIMARY[task]
    values = []
    for r in rows:
        k = r["sample_id"]
        a, b, c, d = [
            measures(task, r["gt"], q[k]["pred"])[metric]
            for q in (base, preds, clear["baseline"], clear[name])
        ]
        values.append((a, b, c, d, (b - a) - (d - c)))
    camera, method, digital, digital_method, delta = zip(*values, strict=True)
    return dict(
        n=len(values),
        metric=metric,
        photo=fmean(camera),
        photo_method=fmean(method),
        clean=fmean(digital),
        clean_method=fmean(digital_method),
        difference=fmean(delta),
        ci95=paired_interval(delta, [r["group_id"] for r in rows]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mathml",
        action="store_true",
        help="Audit formula rendering using optional Node.js and KaTeX",
    )
    parser.add_argument(
        "folder",
        type=Path,
        help="Matrix model folder, e.g. runs/tri_audit/matrix/public_dev/paddle18",
    )
    parser.add_argument("--methods", nargs="+", default=["bvce_c3e", "guarded"])
    parser.add_argument("--paired-clean", type=Path, help="Digital model folder for screen_check")
    parser.add_argument(
        "--frame-check",
        type=Path,
        metavar="BENCH_ROOT",
        help="Also replay the post-hoc caption veto against original images.",
    )
    parser.add_argument(
        "--no-controls",
        action="store_true",
        help="Skip costly selector replays. Retain the inexpensive format-only control.",
    )
    args = parser.parse_args()
    folder = args.folder
    manifest = folder.parent / "manifest.jsonl"
    run = read(folder / "run.json")
    if digest(manifest) != run["manifest_sha256"]:
        raise ValueError("Manifest fingerprint mismatch")
    rows = read_rows(manifest)
    if not rows or any(
        (
            r["source"]
            not in {"omnidocbench_block", "funsd_word", "ocrbench_hme", "real5_omnidocbench_block"}
            and not r["source"].startswith("omnidoc16_")
        )
        or r.get("tier") not in {"simple", "target", "other"}
        for r in rows
    ):
        raise ValueError("Expected the annotated public mini split")
    base = paired(folder / "baseline.jsonl", rows)
    methods = {name: paired(folder / f"{name}.jsonl", rows) for name in args.methods}
    clear = paired_clear(args.paired_clean, rows, run, args.methods) if args.paired_clean else None
    result = {
        "manifest": digest(manifest),
        "prediction_sha256": {
            name: digest(folder / f"{name}.jsonl") for name in ["baseline", *methods]
        },
        "results": {},
    }
    if args.mathml and any(r["task"] == "formula" for r in rows):
        from ocr_mech.metrics.mathml import paired_mathml

        result["mathml"] = paired_mathml(rows, base, methods)
    if clear:
        result["clean_sha256"] = {
            name: digest(args.paired_clean / f"{name}.jsonl") for name in clear
        }
    if args.frame_check:
        from ocr_mech.interventions.table_caption import protect_headers

        for name in ("cover_lines", "document_fusion"):
            if name in methods:
                methods[f"{name}_frame"] = protect_headers(
                    args.frame_check, rows, base, methods[name]
                )
    if "focus" in methods and not args.no_controls:
        methods.update(focus_controls(rows, base, methods["focus"], run["methods"]["focus"]))
    if "view_fusion" in methods and not args.no_controls:
        methods.update(
            view_controls(base, methods["view_fusion"], run["methods"]["view_fusion"]["margin"])
        )
    if "spectrum" in methods and not args.no_controls:
        params = run["methods"]["spectrum"]
        for mode in ("filtered", "blur", "both", "displaced", "first"):
            variant = {}
            for k, item in methods["spectrum"].items():
                pred, _ = decide(
                    base[k]["pred"],
                    item["edits"],
                    mode,
                    params["margin"],
                    params["max_edits"],
                    params["horizon"],
                )
                variant[k] = dict(item, pred=pred)
            methods["spectrum_" + mode] = variant
    methods["format_only"] = {
        k: dict(b, pred=layout_prior(b["task"], b["pred"])) for k, b in base.items()
    }
    if "selective" in methods:
        methods["selective_style"] = {
            k: dict(b, pred=layout_prior(b["task"], b["pred"]))
            for k, b in methods["selective"].items()
        }
    if "regional" in methods:
        methods["regional_style"] = {
            k: dict(b, pred=layout_prior(b["task"], b["pred"]))
            for k, b in methods["regional"].items()
        }
        if not args.no_controls:
            methods.update(caption_controls(base, methods["regional"]))
    if not args.no_controls:
        if "guarded" in methods:
            for route in ("rulings", "glyph", "formula_ink", "tag", "image_choice"):
                out = {}
                for k, item in methods["guarded"].items():
                    pred = item["pred"] if item.get("route") == route else base[k]["pred"]
                    if route == "image_choice":
                        pred = item.get(route, base[k]["pred"])
                    out[k] = dict(item, pred=pred)
                methods["only_" + route] = out
    for name in () if args.no_controls else ("view_replay", "span_replay"):
        if name in methods:
            margin = run["methods"][name]["margin"]
            for mode in ("original", "scale", "mean", "oracle"):
                methods[f"{name}_{mode}"] = control(rows, base, methods[name], mode, margin)
    for name in () if args.no_controls else ("factorial", "anchored"):
        if name not in methods:
            continue
        params = run["methods"][name].copy()
        params.pop("engine")
        cfg = FactorialConfig(**params)
        for mode in (
            "likelihood",
            "history",
            "visual",
            "additive",
            "interaction",
            "conditional",
            "anchored",
            "oracle",
        ):
            if mode != cfg.selector:
                methods[f"{name}_{mode}"] = control(
                    rows, base, methods[name], mode, cfg.margin, cfg
                )
    if not args.no_controls and "detail_replay" in methods and "bvce_c3e" in methods:
        for mode in ("syntax_only", "no_discount", "one_grid", "full_discount"):
            alt = {}
            for sid, info in methods["detail_replay"].items():
                gains = info["gains"]
                use = bool(gains) and (
                    mode == "syntax_only"
                    or detail_accept(
                        gains[:1] if mode == "one_grid" else gains,
                        {"one_grid": 0.5, "no_discount": 0, "full_discount": 1}.get(mode, 0),
                        0,
                    )
                )
                selected = methods["bvce_c3e"][sid] if use else base[sid]
                alt[sid] = dict(info, pred=selected["pred"])
            methods[f"detail_{mode}"] = alt
    for task, primary in PRIMARY.items():
        for tier in (
            "target",
            "simple",
            "all",
            "mixed",
            "numbers",
            "scope",
            "short_or_linear",
            "other",
        ):
            sub = [
                r
                for r in rows
                if r["task"] == task and (tier == "all" or tier in (r["tier"], r["stratum"]))
            ]
            if not sub:
                continue
            label = f"{task}.{tier}"
            result["results"][label] = {}
            for name, preds in methods.items():
                entry = summarize(sub, base, preds)
                if clear and name in clear:
                    entry["paired_digital"] = transfer(sub, base, preds, clear, name)
                if name not in args.methods:
                    # Offline selectors reuse the measured trajectories. No independent timing.
                    for k in ("latency_ratio", "p50_s", "p95_s"):
                        entry.pop(k)
                result["results"][label][name] = entry
                m = entry["metrics"][primary]
                print(
                    label,
                    name,
                    primary,
                    round(m["baseline"], 5),
                    round(m["method"], 5),
                    f"{m['wins']}W/{m['losses']}L harm={entry['correct_to_wrong']}/{entry['baseline_exact']}",
                )
    save(folder / "public_report.json", result)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Export paired metrics, without sample content, from the two frozen-model scorers."""

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ocr_mech.config import digest, read
from ocr_mech.metrics.public_mini import PRIMARY


def entries(path, every):
    folder = path.parent
    suite = folder.parent.name
    report = read(path)
    if digest(folder.parent / "manifest.jsonl") != report["manifest"]:
        raise ValueError(f"Manifest changed: {path}")
    if (
        "candidate_sha256" in report
        and digest(folder / "candidate_probe.json") != report["candidate_sha256"]
    ):
        raise ValueError(f"Candidate probe changed: {path}")
    for method, expected in report["prediction_sha256"].items():
        if digest(folder / (method + ".jsonl")) != expected:
            raise ValueError(f"Stale score for {folder}/{method}")
    for label, results in report["results"].items():
        task, _, tier = label.partition(".") if "." in label else ("text", ".", label)
        if not every and tier not in ("all", "target", "ordinary", "simple"):
            continue
        for name, result in results.items():
            if (
                not every
                and name not in report["prediction_sha256"]
                and name
                not in {
                    "format_only",
                    "regional_style",
                    "title_prior",
                    "border_only",
                    "outside_only",
                    "ctc_direct",
                    "ctc_oracle",
                    "union_oracle",
                    "ctc_ctc",
                    "ctc_lm",
                    "ctc_unbounded",
                    "stop_first",
                    "stop_boundary",
                    "stop_one_more",
                    "span_whole",
                    "span_whole_half",
                    "span_whole_content",
                    "span_half",
                    "span_original",
                    "span_reverse",
                    "span_first",
                    "span_map",
                    "span_map_content",
                    "span_ctc",
                    "span_vlm",
                    "span_unprotected",
                    "cover_native",
                    "cover_lines_frame",
                    "document_fusion_frame",
                    "rescaled_only",
                    "views_whole",
                    "views_map_content",
                    "views_first",
                    "views_unprotected",
                    "unit_length",
                    "unit_no_split",
                    "flank_right",
                    "flank_end",
                    "flank_target",
                    "flank_displaced",
                    "flank_no_control",
                    "flank_wrong",
                    "split_full",
                    "split_first",
                    "split_both",
                    "cut_late",
                    "cut_dual",
                    "joint_dual",
                    "joint_split",
                    "margin_four",
                    "veto_near",
                    "veto_displaced",
                    "local_matched_lm",
                    "local_matched_ctc",
                    "local_matched_joint",
                    "spectrum_both",
                    "spectrum_first",
                    "focus_oracle",
                    "focus_whole",
                    "focus_first",
                    "focus_loss",
                    "focus_zoom",
                    "focus_wrong",
                    "focus_zoom_wrong",
                    "anchored_oracle",
                    "factorial_oracle",
                    "span_replay_oracle",
                }
            ):
                continue
            if (
                not every
                and task != "table"
                and name
                in {
                    "title_prior",
                    "border_only",
                    "outside_only",
                    "cover_lines_frame",
                    "document_fusion_frame",
                }
            ):
                continue
            if not every and task == "formula" and name in {"format_only", "regional_style"}:
                continue
            metric = PRIMARY[task]
            primary = result["metrics"][metric]
            side = {"text": "content_CER", "formula": "body_token_error", "table": "TEDS-S"}[task]
            secondary = result["metrics"][side]
            paired = result.get("paired_digital", {})
            tree = (
                report.get("mathml", {}).get("methods", {}).get(name, {}).get(tier, {})
                if task == "formula"
                else {}
            )
            yield dict(
                model=folder.name,
                suite=suite,
                task=task,
                tier=tier,
                method=name,
                n=result["n"],
                groups=result["groups"],
                changes=result["changes"],
                metric=metric,
                base=primary["baseline"],
                value=primary["method"],
                delta=primary["delta"],
                lo=primary["ci95"][0],
                hi=primary["ci95"][1],
                wins=primary["wins"],
                losses=primary["losses"],
                base_exact=result["baseline_exact"],
                rescues=result["wrong_to_correct"],
                harmed=result["correct_to_wrong"],
                harmed_groups=result["groups_harmed"],
                upper95_group=result["group_harm_upper95"],
                truncated=result["truncated"],
                secondary=side,
                secondary_base=secondary["baseline"],
                secondary_value=secondary["method"],
                spans=result.get("spans"),
                faithful=result.get("faithful"),
                restored=result.get("restored"),
                aligned_source=result.get("aligned_source"),
                aligned_corrected=result.get("aligned_corrected"),
                aligned_other=result.get("aligned_other"),
                aligned_ambiguous=result.get("aligned_ambiguous"),
                prior_to_source=result.get("prior_to_source"),
                source_to_prior=result.get("source_to_prior"),
                source_lost=result.get("source_lost"),
                mathml_n=tree.get("n"),
                mathml_err=tree.get("error"),
                mathml_exact=tree.get("exact"),
                paired_clean_base=paired.get("clean"),
                paired_clean_value=paired.get("clean_method"),
                paired_difference=paired.get("difference"),
                manifest_sha256=report["manifest"],
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--all", action="store_true", help="Include every offline selector and sub-stratum."
    )
    args = parser.parse_args()
    paths = sorted(
        p
        for name in ["line_report.json", "public_report.json"]
        for p in args.matrix.glob("*/*/" + name)
    )
    rows = [r for p in paths for r in entries(p, args.all)]
    if not rows:
        raise ValueError("No paired reports found")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: round(v, 9) if isinstance(v, float) else v for k, v in r.items()})
    print(len(paths), "reports,", len(rows), "rows", args.output)


if __name__ == "__main__":
    main()

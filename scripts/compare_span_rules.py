"""Compare recombination rules by group, with paired controls at the same edit budget."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from score_lines import controls
from score_public_mini import paired

from ocr_mech.config import digest, read
from ocr_mech.data.server import read_rows
from ocr_mech.interventions.span_fusion import lattice
from ocr_mech.metrics.faithful import transitions
from ocr_mech.metrics.public_mini import compact, paired_interval, summarize

PREVIOUS = ["vis_check", "vis_probe", "vis_shift", "vis_sibling", "hwdb_check", "hwdb_repeat"]
EXTREME = {"hwdb_04480", "hwdb_05527"}


def matched_whole(rows, systems):
    """Give the two-transcript selector as many changed lines as the robust selector."""
    base = systems["baseline"]
    records = systems["span_fusion"]
    n = 0
    rank = []
    out = {}
    for r in rows:
        k = r["sample_id"]
        item = records[k]
        out[k] = base[k]
        n += int(item["pred"] != base[k]["pred"])
        if item.get("scores"):
            scores = item["scores"]
            rank.append((scores[0] - scores[-1], k))
    for _, k in sorted(rank)[:n]:
        out[k] = dict(records[k], pred=records[k]["line_read"])
    if n != sum(item["pred"] != base[k]["pred"] for k, item in out.items()):
        raise ValueError("Failed to match the change budget")
    return out


def matched_first(rows, systems):
    """Rank the first-token rule at equal changed-line count, without using labels."""
    out = {}
    gains = {}
    ranks = []
    budget = 0
    for row in rows:
        key = row["sample_id"]
        b = systems["baseline"][key]
        r = systems["span_fusion"][key]
        budget += int(b["pred"] != r["pred"])
        out[key] = b
        if not r.get("scores") or not r["content"]:
            continue
        gains[key] = {
            i: min(e["ctc"] + e["first"] for e in edges)
            for i, edges in enumerate(r["edges"])
            if r["content"] & (1 << i)
        }
        ranks.append((-max(gains[key].values()), key))
    if not budget:
        return out
    if budget > len(ranks):
        raise ValueError("Not enough comparable candidates")
    # One global cutoff, with deterministic line-ID tie-breaking at the cutoff.
    included = sorted(ranks)[:budget]
    cutoff = -included[-1][0]
    for _, key in included:
        record = systems["span_fusion"][key]
        mask = sum(1 << i for i, v in gains[key].items() if v >= cutoff)
        choices = lattice(out[key]["pred"], record["line_read"], record["regions"])
        out[key] = dict(record, pred=choices[mask])
    if budget != sum(row["pred"] != systems["baseline"][k]["pred"] for k, row in out.items()):
        raise ValueError("Failed to match modified lines")
    return out


def retention(rows, systems):
    """Within original exact lines, count both discordant directions at group level."""
    from scipy.stats import binomtest

    base = systems["baseline"]
    winner = systems["span_fusion"]
    exact = [r for r in rows if compact(base[r["sample_id"]]["pred"]) == compact(r["gt"])]
    groups = [r["group_id"] for r in exact]
    if not exact:
        return

    def harms(predictions):
        return [
            int(compact(predictions[r["sample_id"]]["pred"]) != compact(r["gt"])) for r in exact
        ]

    def damaged(losses):
        return {k for k, h in zip(groups, losses, strict=True) if h}

    candidate = harms(winner)
    tested = damaged(candidate)
    pool = {
        name: systems[name]
        for name in ("span_first", "span_whole", "span_original", "span_map_content")
    }
    pool.update(
        matched_whole=matched_whole(rows, systems), matched_first=matched_first(rows, systems)
    )
    for ref, control in pool.items():
        other = harms(control)
        comparator = damaged(other)
        diff = [b - a for a, b in zip(other, candidate, strict=True)]
        lo, hi = paired_interval(diff, groups)
        n = len(comparator ^ tested)
        k = len(comparator - tested)
        before = summarize(rows, base, control)
        after = summarize(rows, base, winner)
        yield dict(
            ref=ref,
            n=len(rows),
            original_exact=len(exact),
            groups=len(set(groups)),
            ref_changes=before["changes"],
            changes=after["changes"],
            ref_cer=before["metrics"]["CER"]["method"],
            cer=after["metrics"]["CER"]["method"],
            ref_rescues=before["wrong_to_correct"],
            rescues=after["wrong_to_correct"],
            ref_harmed=sum(other),
            harmed=sum(candidate),
            harm_delta=sum(diff) / len(diff),
            lo=lo,
            hi=hi,
            only_ref_loses=k,
            only_full_loses=n - k,
            both_lose=len(comparator & tested),
            mcnemar_two_sided=binomtest(k, n).pvalue if n else 1.0,
        )


def measures(rows, preds):
    data = dict(preds, matched_whole=matched_whole(rows, preds))
    records = [data["span_fusion"][r["sample_id"]] for r in rows]
    multi = [r for r in records if len(r.get("scores", [])) > 2]
    stats = dict(
        proposed=sum(bool(r.get("scores")) for r in records),
        multi=len(multi),
        combined=sum(r.get("triggers", 0) > 1 for r in records),
        novel=sum(0 < r.get("selected", 0) < len(r["scores"]) - 1 for r in multi),
    )
    for ref in (
        "baseline",
        "boundary_sum",
        "span_whole",
        "span_first",
        "span_map_content",
        "span_original",
        "span_unprotected",
        "matched_whole",
        "cover_native",
        "cover_lines",
    ):
        if ref not in data:
            continue
        if ref == "baseline":
            names = list(data)
        elif ref == "cover_native":
            names = ["cover_lines"]
        else:
            names = ["span_fusion"]
            if "cover_lines" in data and ref != "cover_lines":
                names.append("cover_lines")
        for name in names:
            summary = summarize(rows, data[ref], data[name])
            metric = summary["metrics"]["CER"]
            alt = summary["metrics"]["content_CER"]
            trans = transitions(rows, data["baseline"], data[name])
            yield dict(
                ref=ref,
                method=name,
                n=len(rows),
                groups=summary["groups"],
                before=metric["baseline"],
                after=metric["method"],
                lo=metric["ci95"][0],
                hi=metric["ci95"][1],
                changes=summary["changes"],
                wins=metric["wins"],
                losses=metric["losses"],
                correct=summary["baseline_exact"],
                rescues=summary["wrong_to_correct"],
                harmed=summary["correct_to_wrong"],
                upper95=summary["group_harm_upper95"],
                content_before=alt["baseline"],
                content_after=alt["method"],
                aligned_source=trans.get("aligned_source"),
                prior_to_source=trans.get("prior_to_source"),
                source_lost=trans.get("source_lost"),
                **stats,
            )


def union(matrix, model, suites, comparisons=(), minimal=False):
    rows = []
    names = (
        "baseline",
        "boundary_sum",
        "span_fusion",
        "regional_units",
        "regional_lite",
        *comparisons,
    )
    if model == "ovis" or minimal:
        names = ("baseline", "span_fusion", *comparisons)
    methods = {name: {} for name in names}
    identity = None
    for suite in suites:
        folder = matrix / suite / model
        path = folder.parent / "manifest.jsonl"
        run = read(folder / "run.json")
        if digest(path) != run["manifest_sha256"]:
            raise ValueError(f"Stale manifest in {folder}")
        batch = read_rows(path)
        if any(r["task"] != "text" for r in batch):
            raise ValueError("Span comparisons require text")
        rows.extend(batch)
        params = {n: run["methods"][n] for n in names}
        spec = (run["runtime"], run["model"], params)
        if identity is not None and identity != spec:
            raise ValueError("Mixed decoding parameters")
        identity = spec
        for n in names:
            current = paired(folder / (n + ".jsonl"), batch)
            if methods[n].keys() & current.keys():
                raise ValueError("Duplicated rows")
            methods[n].update(current)
    methods.update(controls(methods, params, methods["baseline"]))
    for key, r in methods["span_fusion"].items():
        if "boundary_sum" in methods and r.get("line_read") != methods["boundary_sum"][key].get(
            "line_read"
        ):
            raise ValueError(f"Line readers disagree at {key}")
    return rows, methods


def report(args, risks=None):
    for model in args.models:
        rows, preds = union(args.matrix, model, args.suites, args.compare, args.minimal)
        if risks is not None:
            risks.extend(
                dict(model=model, suites="+".join(args.suites), **x) for x in retention(rows, preds)
            )
        if args.suites == PREVIOUS:
            # Exploratory, identified after seeing the previous whole-line result.
            # Keep the complete comparison primary, repeat without two outliers.
            if not EXTREME <= {r["sample_id"] for r in rows}:
                raise ValueError("Missing sensitivity cases")
            sensitivity = [r for r in rows if r["sample_id"] not in EXTREME]
        else:
            sensitivity = []
        for tier, sub in [
            ("all", rows),
            ("annotated", [r for r in rows if r["spans"]]),
            (
                "ordinary",
                [
                    r
                    for r in rows
                    if r["source"] == "viscgec"
                    and r["meta"]["kind"] in ("normal_handwriting", "normal_exact")
                ],
            ),
            ("hwdb", [r for r in rows if r["source"] == "casia_hwdb2"]),
            ("sensitivity", sensitivity),
        ]:
            if sub:
                for item in measures(sub, preds):
                    yield dict(model=model, suites="+".join(args.suites), tier=tier, **item)


def write_results(path, rows):
    if not rows:
        raise ValueError("No comparable rows")
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 9) if isinstance(v, float) else v for k, v in row.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("--models", nargs="+", default=["paddle18", "paddle16"])
    parser.add_argument("--suites", nargs="+", default=PREVIOUS)
    parser.add_argument("--compare", nargs="+", default=[])
    parser.add_argument(
        "--minimal", action="store_true", help="Only require baseline and span_fusion"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--retention", type=Path, help="Additional paired original-correct risk table"
    )
    args = parser.parse_args()
    risks = [] if args.retention else None
    write_results(args.output, list(report(args, risks)))
    if args.retention:
        write_results(args.retention, risks)

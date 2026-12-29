"""Rescore existing outputs with the same labels, including the repository document metrics."""

from argparse import ArgumentParser
from collections import defaultdict
from math import isclose
from pathlib import Path

from ocr_mech.experiments import classical as job
from ocr_mech.metrics import dataset_scores, mini_cases, omni_upstream
from ocr_mech.metrics.classical_rates import text_rates
from ocr_mech.metrics.classical_trial import MODELS
from ocr_mech.report.classical_accuracy import predictions
from ocr_mech.report.classical_summary import export, table


def extend(drafts, extra):
    if set(drafts) != set(extra):
        raise ValueError("Different sets of inputs")
    for key, values in extra.items():
        for method, text in values.items():
            if drafts[key].setdefault(method, text) != text:
                raise ValueError(f"Different {method} on {key}")


def full(pairs, model, split, language=None):
    if not pairs:
        raise ValueError("Missing transcripts")
    for method in pairs[0][1]:
        values = text_rates((row["gt"], rec[method], language or row["lang"]) for row, rec in pairs)
        yield dict(model=model, split=split, method=method, **values)


def benchmark(model, split, rows, texts, pair, reference):
    datasets = defaultdict(list)
    for r in rows:
        datasets[r["source"]].append(r)
    for source, subset in datasets.items():
        evaluate = (
            mini_cases.evaluate_cases if source in mini_cases.LOCAL else dataset_scores.evaluate
        )
        for method in (
            "native",
            "guided",
            "pp6",
            "reference",
            "checked",
            "checked_reference",
            "checked_combine",
        ):
            outputs = {k: {"pred": v[method]} for k, v in texts.items()}
            data, _, _ = evaluate(subset, outputs, pair)
            key = (model, split, data["dataset"], data["metric"])
            score = data[data["metric"]]
            field = {"native": "baseline", "checked": "checked", "checked_reference": "score"}.get(
                method
            )
            if field and not isclose(score, float(reference[key][field]), abs_tol=1e-12):
                raise ValueError(f"Changed benchmark score for {key} {method} {score}")
            changed = sum(
                texts[r["sample_id"]][method] != texts[r["sample_id"]]["native"] for r in subset
            )
            yield {
                "model": model,
                "split": split,
                "dataset": data["dataset"],
                "method": method,
                "metric": data["metric"],
                "n": len(subset),
                "changed": changed,
                "score": score,
                "baseline": float(reference[key]["baseline"]),
                "delta": score - float(reference[key]["baseline"]),
            }


def run(args):
    base = table(args.archive, "final-audit-scores")
    reference = {
        (r["model"], r["split"], r["dataset"], r["metric"]): r
        for r in base
        if r["scope"] == "paragraph" and r["variant"] == "support_checked"
    }
    pair = omni_upstream.upstream_pairs(args.upstream)
    ocr, docs = [], []
    for model in MODELS:
        for split in ("transfer", "hanzi", "flow", "insert"):
            rows = job.roster(args.root, None, split)
            texts = predictions(args.root, split, model)
            if split in ("transfer", "flow"):
                extend(texts, job.read(args.root / f"{split}-vote/{split}-{model}.json")["texts"])
            if split != "hanzi":
                folder = "insert-doubles" if split == "insert" else "doubles"
                extend(texts, job.read(args.root / folder / f"{split}-{model}.json")["texts"])
            if set(texts) != {r["sample_id"] for r in rows}:
                raise ValueError("Incomplete synthetic reads")
            items = [(r, texts[r["sample_id"]]) for r in rows]
            ocr.extend(full(items, model, split, "zh" if split == "hanzi" else "en"))
        combined = []
        for split in ("lock", "dev"):
            rows = job.roster(args.root, args.bench, split)
            data = job.read(args.root / f"mini-scores/{split}-{model}.json")
            if data["inputs"] != [r["sha256"] for r in rows]:
                raise ValueError("Historical inputs differ")
            texts = data["texts"]
            extend(texts, job.read(args.root / f"checked-scores/{split}-{model}.json")["texts"])
            docs.extend(benchmark(model, split, rows, texts, pair, reference))
            items = [(r, texts[r["sample_id"]]) for r in rows if r["source"] != "chaos_bench_block"]
            ocr.extend(full(items, model, split))
            combined.extend(items)
        ocr.extend(full(combined, model, "controls"))
    export(args.root / "diagnostics/ocr.csv", ocr)
    export(args.root / "diagnostics/benchmarks.csv", docs)
    print(len(ocr), "OCR summaries and", len(docs), "benchmark summaries")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("runs/classical"))
    cli.add_argument("--bench", type=Path, default=Path("data/benchmarks"))
    cli.add_argument("--archive", type=Path, default=Path("docs/records/evidence"))
    cli.add_argument("--upstream", type=Path, default=Path("runs/tri_audit/dataset_scores"))
    run(cli.parse_args())

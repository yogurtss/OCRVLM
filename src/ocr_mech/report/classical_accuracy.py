"""Build the exact-match view from saved transcripts, independently checking each table."""

from __future__ import annotations

import base64
import json
from collections import Counter
from pathlib import Path

from ..config import digest, read
from ..data.server import read_rows
from ..metrics.classical_trial import MODELS, errors
from ..metrics.printed_pairs import normalize
from .classical_summary import table


def rates(rows):
    """Pool counts before taking ratios, including for the two historical batches."""
    fields = ("chars", "errors", "exact", "fixed", "spoiled")
    counts = Counter()
    for row in rows:
        counts["n"] += int(row.get("lines") or row["pages"])
        counts.update({k: int(row[k]) for k in fields})
    if not counts["n"] or not counts["chars"]:
        raise ValueError("No scored texts")
    return dict(
        counts,
        exact_pct=100 * counts["exact"] / counts["n"],
        character_pct=100 * (1 - counts["errors"] / counts["chars"]),
    )


def predictions(root, split, model):
    path = (
        root / "hanzi" / f"{model}.json"
        if split == "hanzi"
        else root / f"{split}-scores" / f"{split}-{model}.json"
    )
    return read(path)["texts"]


def cases(root, split, stats):
    """Embed only generated test images. Do not include historical source material."""
    pages = read_rows(root / "pages" / f"{split}.jsonl")
    data = {m: predictions(root, split, m) for m in MODELS}
    keys = {r["sample_id"] for r in pages}
    if len(keys) != len(pages) or any(set(d) != keys for d in data.values()):
        raise ValueError(f"Unexpected sample list for {split}")
    checks = {(m, k): Counter() for m in MODELS for k in ("native", "guided", "pp6")}
    items = []
    for page in pages:
        key = page["sample_id"]
        truth = normalize(page["gt"])
        path = root / "pages" / page["image"]
        if digest(path) != page["sha256"]:
            raise ValueError(f"Image mismatch on {key}")
        item = {
            "id": key,
            "gt": truth,
            "image": base64.b64encode(path.read_bytes()).decode("ascii"),
        }
        for m, source in data.items():
            texts = source[key]
            item[m] = [normalize(texts[k]) for k in ("native", "guided")]
            if item.setdefault("pp6", normalize(texts["pp6"])) != normalize(texts["pp6"]):
                raise ValueError(f"Different PP6 references for {key}")
            original = item[m][0] == truth
            for method in ("native", "guided", "pp6"):
                dist = errors(truth, texts[method])
                checks[m, method].update(
                    n=1,
                    chars=len(truth),
                    errors=dist,
                    exact=int(dist == 0),
                    fixed=int(not original and dist == 0),
                    spoiled=int(original and dist > 0),
                )
        items.append(item)
    for (m, method), counts in checks.items():
        if any(stats[m][method][k] != v for k, v in counts.items()):
            raise ValueError(f"Transcript and aggregate disagree for {split}/{m}/{method}")
    return items


def build_accuracy(root, rows, template, out):
    payload = {}
    diagnostics = root / "diagnostics"
    extra = {}
    if (diagnostics / "ocr.csv").exists():
        for row in table(diagnostics, "ocr"):
            key = (row["model"], row["split"], row["method"])
            if key in extra:
                raise ValueError(f"Duplicate OCR scores for {key}")
            extra[key] = row
    for split in ("transfer", "hanzi", "flow", "insert", "controls"):
        subset = {"hanzi": "all", "controls": "controls"}.get(split, "printed")
        parts = ("lock", "dev") if split == "controls" else (split,)
        summary = {}
        for model in MODELS:
            scores = {}
            for method in ("native", "guided", "pp6"):
                selected = [
                    r
                    for r in rows
                    if r["split"] in parts
                    and r["subset"] == subset
                    and r["method"] == method
                    and r["model"] == model
                ]
                if sorted(r["split"] for r in selected) != sorted(parts):
                    raise ValueError(f"Missing or duplicate results for {split}/{model}/{method}")
                scores[method] = rates(selected)
                if extra:
                    row = extra[model, split, method]
                    current = scores[method]
                    if any(int(row[k]) != current[k] for k in ("n", "exact", "errors", "chars")):
                        raise ValueError(f"Metric totals differ for {split}/{model}/{method}")
                    for key in ("words", "word_errors", "insert", "replace", "delete", "english"):
                        current[key] = int(row[key])
                    for key in ("cer", "wer", "ned"):
                        current[key] = 100 * float(row[key]) if row[key] else None
            for result in scores.values():
                before = scores["native"]
                if before["exact"] + result["fixed"] - result["spoiled"] != result["exact"] or (
                    before["n"],
                    before["chars"],
                ) != (result["n"], result["chars"]):
                    raise ValueError(f"Inconsistent totals for {split}/{model}")
            summary[model] = scores
        items = cases(root, split, summary) if split != "controls" else []
        payload[split] = {"stats": summary, "items": items}
    source = Path(template).read_text(encoding="utf8")
    if source.count("__ACCURACY_DATA__") != 1:
        raise ValueError("Invalid accuracy template")
    blob = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    out.write_text(
        source.replace("__ACCURACY_DATA__", blob.replace("<", "\\u003c")), encoding="utf8"
    )

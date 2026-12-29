"""Merge repeated checks with strict agreement, and build a self-contained local viewer."""

from __future__ import annotations

import base64
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from ..config import digest, read
from ..data.server import read_rows
from ..metrics.classical_trial import errors

SOURCES = (
    "early/scores",
    "mini-scores/scores",
    "input-scores/scores",
    "checked-scores/scores",
    "mini-vote/scores",
    "mini-local/scores",
    "transfer-scores/scores",
    "transfer-vote/scores",
    "flow-scores/scores",
    "flow-vote/scores",
    "flow-local/scores",
    "doubles/scores",
    "insert-scores/scores",
    "insert-doubles/scores",
    "hanzi/scores",
    "continue/paddle18/pilot",
    *(f"continue/{m}/{s}" for m in ("paddle18", "paddle16") for s in ("lock", "dev", "transfer")),
    "isolated/paddle18/scores",
    "isolated/paddle16/scores",
)


def merge(tables):
    result = {}
    for table in tables:
        for row in table:
            key = tuple(row[k] for k in ("model", "split", "subset", "method"))
            record = result.setdefault(key, {})
            for name, value in row.items():
                if value != "" and record.setdefault(name, value) != value:
                    raise ValueError(f"Repeated experiment disagrees on {name} for {key}")
    return list(result.values())


def table(root, name):
    with (root / (name + ".csv")).open(encoding="utf8", newline="") as fp:
        data = list(csv.DictReader(fp))
    if not data:
        raise ValueError(f"Empty table {name}")
    return data


def export(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    names = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=names, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def double_effects(root):
    """Errors changed by the extra pass, measured relative to guided rather than native."""
    for split in ("transfer", "flow", "insert"):
        pages = read_rows(root / "pages" / (split + ".jsonl"))
        folder = "insert-doubles" if split == "insert" else "doubles"
        for model in ("paddle18", "paddle16"):
            texts = read(root / folder / f"{split}-{model}.json")["texts"]
            totals = defaultdict(Counter)
            groups = defaultdict(Counter)
            for row in pages:
                text = texts[row["sample_id"]]
                a = errors(row["gt"], text["guided"])
                for method in ("double", "double_strict"):
                    b = errors(row["gt"], text[method])
                    for subset in (
                        "all",
                        row.get("condition", "delta_" + str(row["delta"])),
                        row["face"],
                    ):
                        totals[subset, method].update(
                            pages=1,
                            before=a,
                            after=b,
                            better=int(b < a),
                            worse=int(b > a),
                            spoiled=int(a == 0 and b > 0),
                            changed=int(text["guided"] != text[method]),
                        )
                        groups[subset, method][row["group_id"]] += a - b
            for (subset, method), counts in totals.items():
                diffs = groups[subset, method].values()
                yield dict(
                    model=model,
                    split=split,
                    subset=subset,
                    method=method,
                    **counts,
                    groups=len(diffs),
                    wins=sum(n > 0 for n in diffs),
                    losses=sum(n < 0 for n in diffs),
                )


def summarize(root, out):
    data = merge(table(root, name) for name in SOURCES)
    checks = {
        "english": {"pilot", "transfer"},
        "hanzi": {"hanzi"},
        "paragraphs": {"lock", "dev"},
        "flow": {"flow"},
        "insert": {"insert"},
    }
    for dest, splits in checks.items():
        export(out / f"classical-{dest}.csv", [r for r in data if r["split"] in splits])
    for name, source in (
        ("primary", "transfer-scores/primary"),
        ("positions", "diagnostics/positions"),
        ("candidates", "diagnostics/proposals"),
        ("omissions", "diagnostics/omissions"),
        ("fonts", "diagnostics/fonts"),
        ("paths", "paths/scores"),
    ):
        export(out / f"classical-{name}.csv", table(root, source))
    stats = table(root, "mini-local/limits") + table(root, "flow-local/limits")
    export(out / "classical-eligibility.csv", stats)
    export(out / "classical-doubles.csv", list(double_effects(root)))
    for name in ("ocr", "benchmarks"):
        if (root / "diagnostics" / (name + ".csv")).is_file():
            export(out / f"classical-{name}.csv", table(root, f"diagnostics/{name}"))
    return data


def examples(root):
    cases = {
        "transfer": [
            ("transfer_034_constan.ttf_0_OX", "多印了一个字母"),
            ("transfer_025_constan.ttf_0_XO", "少印了一个字母"),
            ("transfer_012_constan.ttf_1_XX", "两处都印成同一变体"),
            ("transfer_022_constan.ttf_0_OX", "把本来正确的字改错"),
        ],
        "hanzi": [
            ("hanzi_10_Deng.ttf_14_altered", "两款识别器都读成熟词"),
            ("hanzi_02_simfang.ttf_14_altered", "保留原稿中的异常字"),
        ],
        "insert": [
            ("insert_13_bahnschrift.ttf_normal", "1.6 误改 still · Bahnschrift"),
            ("insert_13_times.ttf_normal", "同一句换字体 · Times New Roman"),
        ],
    }
    cards = []
    for split, keys in cases.items():
        rows = {row["sample_id"]: row for row in read_rows(root / "pages" / (split + ".jsonl"))}
        readers = {}
        for model in ("paddle18", "paddle16"):
            file = (
                root / "hanzi" / (model + ".json")
                if split == "hanzi"
                else root / f"{split}-scores" / f"{split}-{model}.json"
            )
            readers[model] = read(file)["texts"]
        for key, title in keys:
            row = rows[key]
            path = root / "pages" / row["image"]
            if digest(path) != row["sha256"]:
                raise ValueError("Example image changed")
            info = {
                "key": key,
                "title": title,
                "image": base64.b64encode(path.read_bytes()).decode("ascii"),
                "gt": row["gt"],
            }
            for model, texts in readers.items():
                info[model] = {k: texts[key][k] for k in ("native", "guided", "no_mask", "pp6")}
                if split == "insert":
                    expanded = read(root / "diagnostics" / f"bahnschrift-{model}.json")
                    info[model]["expanded"] = expanded[key]["guided"]["pred"]
            cards.append(info)
    return cards


def viewer(root, data, source, out):
    wanted = {
        "transfer": {
            "printed",
            "mode_OO",
            "mode_XX",
            "mode_OX",
            "mode_XO",
            "delta_0",
            "delta_1",
            "delta_-1",
        },
        "hanzi": {"all", "msyh.ttc", "Deng.ttf", "simfang.ttf", "14", "22"},
        "flow": {"printed", "clear", "blur"},
        "insert": {
            "printed",
            "normal",
            "repeat",
            "other",
            "face_times.ttf",
            "face_bahnschrift.ttf",
        },
        "lock": {"chaos_bench_block", "controls"},
        "dev": {"chaos_bench_block", "controls"},
    }
    selected = [r for r in data if r["subset"] in wanted.get(r["split"], set())]
    template = Path(source).read_text(encoding="utf8")
    payload = json.dumps([selected, examples(root)], ensure_ascii=False, allow_nan=False).replace(
        "<", "\\u003c"
    )
    if template.count("__OCR_DATA__") != 1:
        raise ValueError("Invalid report template")
    out.write_text(template.replace("__OCR_DATA__", payload), encoding="utf8")

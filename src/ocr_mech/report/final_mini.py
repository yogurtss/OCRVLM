"""Join the three paired mini comparisons without averaging dissimilar tasks."""

from collections import Counter
from itertools import product
from math import isclose, isfinite
from os.path import relpath
from pathlib import Path
from urllib.parse import quote

from .evidence_tables import MODELS


ARMS = ("support_single", "support_checked", "retained_checked")
CELLS = {
    ("VisCGEC", "text"): ("VisCGEC 单行", "cer", "CER ↓"),
    ("CHAOS-Bench", "text"): ("CHAOS-Bench 区块", "visible_rate", "出现率 ↑"),
    ("OmniDocBench", "text"): ("OmniDocBench 正文", "text_edit", "Edit ↓"),
    ("Real5-OmniDocBench", "text"): ("Real5 正文", "text_edit", "Edit ↓"),
    ("OmniDocBench", "formula"): ("OmniDocBench 公式", "formula_edit", "Edit ↓"),
    ("Real5-OmniDocBench", "formula"): ("Real5 公式", "formula_edit", "Edit ↓"),
    ("OmniDocBench", "table"): ("OmniDocBench 表格", "teds", "TEDS ↑"),
    ("Real5-OmniDocBench", "table"): ("Real5 表格", "teds", "TEDS ↑"),
    ("Synthetic control", "text"): ("合成正文", "cer", "CER ↓"),
    ("Synthetic control", "table"): ("合成表格", "teds", "TEDS ↑"),
}
SPLITS = {"lock": ("原 mini", 375, 104), "dev": ("开发 mini", 391, 102)}


def combined(items):
    reference = items[0]
    keys = ("split", "dataset", "task", "model", "scope", "n", "groups", "metric", "denominator",
            "baseline", "checked")
    row = {k: reference[k] for k in keys}
    metric = CELLS[row["dataset"], row["task"]][1]
    if row["metric"] != metric or not 0 < int(row["groups"]) <= int(row["n"]):
        raise ValueError("Inconsistent task")
    if metric == "visible_rate" and int(row["denominator"]) != SPLITS[row["split"]][2]:
        raise ValueError("Count all assigned targets")
    direction = 1 if metric in ("teds", "visible_rate") else -1
    if len(items) != 3 or [x["variant"] for x in items] != list(ARMS):
        raise ValueError("Missing budget")
    for x in items:
        arm = x["variant"]
        if any(x[k] != reference[k] for k in keys):
            raise ValueError("Different reference or population")
        before, after, gain, p = [float(x[k]) for k in ("baseline", "score", "gain", "p_holm")]
        if (not all(map(isfinite, (before, after, gain, p))) or not 0 <= p <= 1 or
                not isclose(gain, direction*(after-before), abs_tol=1e-12)):
            raise ValueError("Invalid gain or probability")
        if arm == ARMS[0] and int(x["pp6_forwards"]):
            raise ValueError("Unexpected PP6 in the single-generation arm")
        if row["scope"] != "paragraph" and x["score"] != row["baseline" if arm == ARMS[0] else "checked"]:
            raise ValueError("Non-paragraph modified")
        row[arm] = x["score"]
        for field in ("gain", "p_holm", "pp6_forwards"):
            row[arm+"_"+field] = x[field]
    return row


def merge(scores):
    index = {}
    for x in scores:
        k = x["split"], (x["dataset"], x["task"]), x["model"], x["variant"]
        if k in index:
            raise ValueError("Duplicate endpoint")
        index[k] = x
    if set(index) != set(product(SPLITS, CELLS, MODELS, ARMS)):
        raise ValueError("Incomplete results")
    rows = []
    for split, cell in product(SPLITS, CELLS):
        sizes = set()
        for model in MODELS:
            entry = combined([index[split, cell, model, arm] for arm in ARMS])
            sizes.add((entry["n"], entry["groups"], entry["denominator"]))
            rows.append(entry)
        if len(sizes) != 1:
            raise ValueError("Unequal model populations")
    if any(sum(int(r["n"]) for r in rows if (r["split"], r["model"]) == (s, m)) != SPLITS[s][1]
           for s, m in product(SPLITS, MODELS)):
        raise ValueError("Wrong total number of images")
    return rows


def display(row):
    fields = ["baseline", *ARMS[:2]]
    if row[ARMS[1]] != row[ARMS[2]]:
        fields.append(ARMS[2])
    text = []
    for name in fields:
        star = "†" if name != "baseline" and float(row[name+"_p_holm"]) < .05 else ""
        text.append(f"{100*float(row[name]):.3f}"+star)
    return " → ".join(text[:3])+(" ["+text[-1]+"]" if len(text) > 3 else "")


def report_links(markdown, csv_path, scores):
    """Only link files that exist, relative to where this copy will be saved."""
    published = Path(__file__).resolve().parents[3]/"docs"/"records"
    reference = published/"evidence"/"final-audit-scores.csv"
    items = [("简表 CSV", csv_path), ("区间与逐来源稳定性", scores)]
    prefix = {"scores.csv": "", "final-audit-scores.csv": "final-audit-"}.get(scores.name)
    if prefix is not None:
        for label, key in (("去掉重叠来源", "distinct"), ("版本间比较", "increment"), ("目标位置核对", "words")):
            items.append((label, scores.with_name(prefix+key+".csv")))
    if reference.is_file() and scores.read_bytes() == reference.read_bytes():
        items.append(("实验总结", published/"2026-12-28-progress.md"))
    links = []
    for label, path in items:
        if path.is_file():
            target = Path(relpath(path.resolve(), markdown.parent.resolve())).as_posix()
            links.append(f"[{label}]({quote(target)})")
    return " · ".join(links)


def render(rows, *, links=None):
    if links is None:
        links = (
            "[简表 CSV](evidence/final-mini.csv) · [区间与逐来源稳定性](evidence/final-audit-scores.csv) · "
            "[去掉重叠来源](evidence/final-audit-distinct.csv) · [版本间比较](evidence/final-audit-increment.csv) · "
            "[目标位置核对](evidence/final-audit-words.csv) · [实验总结](2026-12-28-progress.md)"
        )
    lookup = {(x["split"], (x["dataset"], x["task"]), x["model"]): x for x in rows}
    out = [
        "# 两份历史 mini 的逐项对照", "",
        "从左到右读每格的 **原读 → 单次生成后核对 → 联合复核后核对**。方括号仅列出加上可选段落保护后有变化的分数。"
        "全部指标乘 100。单次版不调用 PP6，只在段落里改字。联合版还沿用单行、公式和表格的专门处理。"
        "每次拒改均保留输出和分母。", "",
        "† 表示与原读按来源组做双侧配对交换，在同清单、同一版本的 30 项中做 Holm 校正后 p < 0.05。"
        "两个版本的分数都有 † 不能据此判断二者之间的差异。两份清单都参与过方法开发，且有三个文档来源相交。", "",
        links,
    ]
    for split, (title, n, labels) in SPLITS.items():
        out += ["", f"## {title}，{n} 张", "",
                f"CHAOS-Bench 的 88 张图共有 {labels} 个指定目标。该行按目标是否出现在整段中计分。",
                "", f"| {title}数据 | 图数 | 指标 | Paddle 1.8 | Paddle 1.6 | Ovis |",
                "|---|---:|---|---:|---:|---:|"]
        for cell, (name, _, metric) in CELLS.items():
            group = [lookup[split, cell, m] for m in MODELS]
            line = [name, group[0]["n"], metric, *(display(r) for r in group)]
            out.append("| "+" | ".join(line)+" |")
        out.append("")
        for method, name in zip(ARMS, ("单次生成后核对", "联合复核后核对", "联合版加段落保护"), strict=True):
            z = Counter()
            for r in rows:
                if r["split"] == split:
                    delta = float(r[method+"_gain"])
                    z.update(better=delta > 1e-12, worse=delta < -1e-12, sig=float(r[method+"_p_holm"]) < .05)
            out.append(f'- {name}改善 {z["better"]} 项，持平 {30-z["better"]-z["worse"]} 项，'
                       f'退步 {z["worse"]} 项。通过校正的有 {z["sig"]} 项。')
    return "\n".join(out)+"\n"

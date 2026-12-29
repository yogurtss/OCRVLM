"""Render the verified, scope-specific comparison table without selecting a winning method."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
from math import isclose, isfinite
from pathlib import Path

from .evidence_tables import MODELS, read_csv
from .minisets import ADDITIONAL, DOCUMENTS, EXPECTED, KEY, LINES


SECTIONS = {
    "原 mini 及包含它的历史合集": ("mini", "archive"),
    "已选文档区域与手写公式": tuple(DOCUMENTS)[2:],
    "配对区域及缩小正文": tuple(ADDITIONAL),
}
NAMES = {
    "CASIA-HWDB2-line": "CASIA", "OmniDocBench": "Omni",
    "Real5-OmniDocBench": "Real5", "OCRBench-HME100k": "HME",
    "Synthetic control": "合成对照", "VisCGEC": "VisCGEC", "CHAOS-Bench": "CHAOS",
}
METRICS = {
    "ar": "AR ↑", "cer": "CER ↓", "text_edit": "正文 Edit ↓",
    "teds": "表格 TEDS ↑", "formula_edit": "公式 Edit ↓",
    "visible_rate": "目标词出现 ↑", "hit_rate": "公式命中 ↑",
}
WORD_ROWS = (
    ("siblings", "all", "同页异常词", 124),
    ("repeat", "all", "旧异常词", 136),
    ("controls", "letters", "普通字母词", 596),
    ("controls", "numbers", "数字字段", 140),
    ("ordinary", "all", "旧普通字段", 100),
)


def rates(*values):
    out = []
    for value in values:
        if value == "" or value is None:
            out.append("—")
            continue
        x = float(value)
        if not isfinite(x):
            raise ValueError("Non-finite score")
        out.append(f"{100*x:.3f}")
    return " → ".join(out)


def index(scores):
    """Reject duplicated or cross-model mismatched denominators, including missing lines."""
    groups = defaultdict(dict)
    for r in scores:
        block = groups[tuple(r[k] for k in KEY)]
        key = r["model"], r["method"]
        if key in block:
            raise ValueError(f"Duplicate score {key}")
        block[key] = r
    totals = Counter()
    result = defaultdict(list)
    for (cohort, dataset, task, protocol), group in groups.items():
        records = list(group.values())
        row = records[0]
        if len({tuple(r[k] for k in ("n", "groups", "scope", "metric", "direction"))
                for r in records}) != 1:
            raise ValueError("Inconsistent summary denominators")
        line = cohort in LINES
        variants = ["spanning_line", "spanning_fields"] if line else [row["method"]]
        if set(group) != {(m, k) for m in MODELS for k in variants}:
            raise ValueError("Incomplete set of models or methods")
        totals[cohort] += int(row["n"])
        label = NAMES[dataset] + " " + METRICS[row["metric"]]
        cells = [f"`{cohort}`", label, row["n"]]
        if line:
            if len({float(r["pp6"]) for r in records}) != 1:
                raise ValueError("Different PP6 controls across models")
            cells.append(rates(row["pp6"]))
        for name in MODELS:
            r = group[name, variants[-1]]
            previous = r.get("previous")
            if bool(previous) != bool(r.get("previous_method")):
                raise ValueError("Missing score or label for the older system")
            if not isclose(float(r["score"]) - float(r["baseline"]), float(r["delta"]), abs_tol=1e-10):
                raise ValueError("Unmatched treatment effect")
            if line:
                single = group[name, variants[0]]
                if any(single[k] != r[k] for k in ("baseline", "previous", "execution")):
                    raise ValueError("Mismatched single and auxiliary readings")
                if not isclose(float(single["score"]), float(r["single"]), abs_tol=1e-10):
                    raise ValueError("Mismatched single-reader control")
                cells.append(rates(r["baseline"], previous, r["single"], r["score"]))
            else:
                cells.append(rates(r["baseline"], previous, r["score"]))
        result[cohort].append("| " + " | ".join(cells) + " |")
    if not groups:
        raise ValueError("Empty comparison")
    return result, dict(totals)


def word_table(words):
    lookup = {}
    for r in words:
        k = r["suite"], r["kind"], r["model"], r["method"]
        if k in lookup or r["reference"] != "raw":
            raise ValueError("Duplicate word control or inconsistent base")
        lookup[k] = r
    for suite, kind, label, n in WORD_ROWS:
        controls = set()
        cells = []
        for name in MODELS:
            counts = []
            for key in ("pp6", "raw", "confirmed_insert", "gap_once"):
                r = lookup[suite, kind, name, key]
                x = int(r["exact"])
                if int(r["n"]) != n or not 0 <= x <= n or not isclose(x / n, float(r["accuracy"])):
                    raise ValueError(f"Invalid denominator on {label}")
                if key == "pp6":
                    controls.add(x)
                else:
                    counts.append(str(x))
            cells.append(" → ".join(counts))
        if len(controls) != 1:
            raise ValueError("Inconsistent PP6 word totals")
        yield "| " + " | ".join([label, str(n), str(controls.pop()), *cells]) + " |"


def render(scores, words):
    groups, size = index(scores)
    if size != EXPECTED:
        raise ValueError(f"Missing full comparison sets {size}")
    out = [
        "# 三个冻结识别器的逐项分数",
        "",
        "[结论与限制](../2026-12-27-miniset.md) · [含区间、改好与改坏数的 CSV](minisets.csv) · "
        "[逐词方法 CSV](words.csv) · [固定规则](../2026-12-27-scope-review.md)",
        "",
        "每行的分母在三款模型间相同。除最后的词框表外均乘 100，箭头表示优化方向。"
        "没有可比较旧方法时记为横线。各批有共享来源，禁止把它们相加当作独立样本。"
        "单行以外按预先指定的区域计分。Omni、Real5 和 HME 分别为 OmniDocBench、"
        "Real5-OmniDocBench 和 OCRBench-HME100k。文字与公式 Edit 以页计，表格 TEDS 以区域计。"
        "CHAOS-Bench 按指定的异常词在区域转录中是否出现计，区域数和目标词数有区别。"
        "`hme_all` 是 25 个开发样本和 75 个检查样本的合计，只用于和旧记录核对。",
        "", "## 单行", "",
        "依次为原读 → 上版 `cover_lines` → 单模型 `spanning_line` → 同图加 PP6 复核 "
        "`spanning_fields`。单独 PP6 是辅助识别器直接读原图的分数。"
        "前五批是历史对照。`vis_dev` 与 `vis_reserve` 是之前另列的两小批。"
        "方格检查批 `grid_check` 直接运行跨度检查，其他批次的同名方法"
        "也可由已生成的完整图、遮挡图和字段读法重放。CSV 的 execution 逐项区分。",
        "",
        "| 批次 | 数据与指标 | 行数 | 单独 PP6 | Paddle 1.8 | Paddle 1.6 | OvisOCR3 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for cohort in LINES:
        out += sorted(groups[cohort])
    for title, cohorts in SECTIONS.items():
        out.extend([
            "", f"## {title}", "",
            "依次为原读 → 上版 → 固定复核。旧行读法为 `cover_lines`，"
            "两版 Paddle 的已有区块读法为 `document_fusion`。固定复核根据用户指定范围行动。"
            "正文块与单行可能调用 PP6，公式和表格只用当前 VLM。",
            "", "| 批次 | 数据与指标 | 区域数 | Paddle 1.8 | Paddle 1.6 | OvisOCR3 |",
            "|---|---|---:|---:|---:|---:|",
        ])
        for cohort in cohorts:
            out += sorted(groups[cohort])
    out.extend([
        "", "## 指定英文词框和数字字段", "",
        "以下是完全匹配的字段数。依次为原读 → 单模型 `confirmed_insert` → "
        "有 PP6 时单次插空 `gap_once`。去空白、区分大小写。框由任务给定。",
        "", "| 样本 | 字段数 | 单独 PP6 | Paddle 1.8 | Paddle 1.6 | OvisOCR3 |",
        "|---|---:|---:|---:|---:|---:|", *word_table(words), "",
    ])
    return "\n".join(out)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--words", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    contents = render(read_csv([args.scores]), read_csv([args.words]))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(contents, encoding="utf8")

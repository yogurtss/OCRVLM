"""Write compact, task-specific comparison tables for each input dataset."""

import csv
from collections import defaultdict
from pathlib import Path
import re


REPORTS = ("summary.md", "summary.csv", "by_task.csv", "suite_summary.csv")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def display(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.5g}"
    return str(value).replace("|", r"\|").replace("\n", " ")


def table(lines, title, rows, fields):
    if not rows:
        return
    fields = {"model": "模型", "method": "方法", **fields}
    lines.extend(
        [f"#### {title}", "", "| " + " | ".join(fields.values()) + " |", "|" + "---|" * len(fields)]
    )
    for row in rows:
        lines.append("| " + " | ".join(display(row[key]) for key in fields) + " |")
    lines.append("")


def section(suite, dataset, rows):
    lines = [
        f"### {display(dataset)} · `{display(suite)}`",
        "",
        f"共 {rows[0]['n']} 条，{rows[0]['sample_groups']} 个文档组。来源 `{display(rows[0]['sources'])}`。",
        "",
    ]
    if any(rows[0][key] is not None for key in ("text_edit", "formula_edit")):
        lines.extend(["Edit 按标注区域计算，每页汇总后取平均。CER 和完全匹配率为项目对照。", ""])
    for prefix, title in (
        ("ocr", "OCR 正文"),
        ("formula", "Formula 公式"),
        ("document", "Document 整页"),
    ):
        fields = {
            prefix + "_n": "样本数",
            prefix + "_cer": "规范化 CER ↓" if prefix == "formula" else "CER ↓",
            prefix + "_exact": "完全匹配数",
            prefix + "_exact_rate": "完全匹配率 ↑",
        }
        edit = {"ocr": "text_edit", "formula": "formula_edit"}.get(prefix)
        if edit and rows[0][edit] is not None:
            fields = {
                edit: ("Text Edit ↓" if prefix == "ocr" else "Formula Edit ↓"),
                edit + "_pages": "页数",
                **fields,
            }
        if prefix == "formula":
            fields["formula_raw_cer"] = "原始 CER ↓"
        if prefix == "ocr":
            for key, label in (
                ("clear_text_cer", "清晰 CER ↓"),
                ("degraded_text_cer", "退化 CER ↓"),
            ):
                if any(r[key] is not None for r in rows):
                    fields[key] = label
        table(lines, title, [r for r in rows if r[prefix + "_n"]], fields)
    table(
        lines,
        "异常片段",
        [r for r in rows if r["spans"]],
        dict(spans="片段数", faithful="忠实识别数", recall="忠实召回率 ↑"),
    )
    fields = dict(tables="样本数", teds="TEDS ↑", teds_s="TEDS-S ↑")
    if any(r["bvce_verified"] is not None for r in rows):
        fields.update(bvce_verified="进入验证", bvce_accepted="采纳修正")
    table(lines, "Table 表格", [r for r in rows if r["tables"]], fields)
    table(
        lines,
        "上下文事件",
        [r for r in rows if r["event_n"]],
        dict(event_n="样本数", event_accuracy="准确率 ↑"),
    )
    table(
        lines,
        "推理开销",
        rows,
        dict(at_limit="触及长度上限", latency_s="秒 / 样本", ratio="相对基线耗时"),
    )
    return lines


def write_reports(folder: Path, trace, results, tasks, suite_totals):
    folder.mkdir(parents=True, exist_ok=True)
    # Keep model/method order from the run plan within each comparable slice.
    results = sorted(results, key=lambda r: (r["suite"], r["dataset"]))
    tasks = sorted(
        tasks, key=lambda r: (r["suite"], r["dataset"], r["task"], r["source"], r["quadrant"])
    )
    write_csv(folder / "summary.csv", results)
    write_csv(folder / "by_task.csv", tasks)
    write_csv(folder / "suite_summary.csv", suite_totals)
    header = [
        f"实验 `{trace['experiment_id']}` · YAML SHA-256 `{trace['config_sha256']}`",
        "",
        "比例以小数表示。CER 越低越好，可能超过 1。仅展示有标注的指标。",
        "",
    ]
    groups = defaultdict(list)
    for row in results:
        groups[row["suite"], row["dataset"]].append(row)
    subdir = folder / "datasets"
    subdir.mkdir(exist_ok=True)
    lines = header.copy()
    for i, ((suite, name), rows) in enumerate(groups.items(), 1):
        part = section(suite, name, rows)
        lines.extend(part)
        # Raw source labels may contain paths or collide after sanitization.
        label = re.sub(r"[^\w.-]+", "_", f"{suite}_{name}")[:60]
        stem = f"{i:02d}_{label}"
        (subdir / f"{stem}.md").write_text("\n".join(header + part), encoding="utf8")
        write_csv(subdir / f"{stem}.csv", rows)
    (folder / "summary.md").write_text("\n".join(lines), encoding="utf8")

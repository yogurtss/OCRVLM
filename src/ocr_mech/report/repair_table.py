"""Match per-task letter review comparisons against the previous all-cohort summary."""

from math import isfinite

from . import checked_table as old
from .evidence_tables import MODELS
from .miniset_table import METRICS, NAMES, rates
from .revisions import WORDS


SPLITS = {"lock": "mini", "dev": "mini_dev"}
SCOPE = {"single": "word_fit_single", "combined": "word_fit_checked"}


def identity(r):
    return r["cohort"], r["model"], r["dataset"], r["task"]


def validate(parent, entry, mode):
    paragraph = parent["scope"] == "paragraph"
    method = SCOPE[mode] if paragraph else ("baseline" if mode == "single" else parent["method"])
    if (entry["method"] != method or any(entry[k] != parent[k] for k in ("n", "groups", "metric", "scope"))
            or not old.close(entry["checked"], parent["score"])
            or not old.close(entry["baseline"], parent["baseline"])):
        raise ValueError(f"Changed starting condition for {identity(parent)}")
    if mode == "single" and int(entry["pp6_forwards"]) != 0:
        raise ValueError("Single generation must use no auxiliary recognizer")
    if not paragraph:
        score = parent["baseline" if mode == "single" else "score"]
        changed = int(entry["changed" if mode == "single" else "vs_checked_changed"])
        if changed or not old.close(entry["score"], score):
            raise ValueError("Spelling method changed a different scope")
    sign = 1 if parent["direction"] == "up" else -1
    diff = float(entry["score"])-float(entry["baseline"])
    if not (old.close(diff, entry["delta"]) and old.close(sign*diff, entry["gain"])):
        raise ValueError("Wrong metric direction")
    if not 0 <= float(entry["p"]) <= float(entry["p_holm"]) <= 1:
        raise ValueError("Invalid paired test")
    for prefix, ref in (("", "baseline"), ("vs_checked_", "checked")):
        low, high = (float(entry[prefix+k]) for k in ("ci_low", "ci_high"))
        wins, losses, changed, rescued, harmed = (int(entry[prefix+k]) for k in old.FIELDS[3:])
        if (not old.close(entry[prefix+"delta"], float(entry["score"])-float(entry[ref]))
                or not isfinite(low) or not isfinite(high) or low > high or not 0 <= rescued <= wins
                or not 0 <= harmed <= losses or not wins+losses <= changed <= int(entry["n"])):
            raise ValueError("Inconsistent matched comparisons")


def augment(row, single, combined, family):
    validate(row, single, "single")
    validate(row, combined, "combined")
    info = dict(row, checked_method=row["method"], checked=row["score"], method=combined["method"],
                score=combined["score"], single=single["score"], single_method=single["method"],
                pp6_forwards=combined["pp6_forwards"], family=family)
    fields = ["gain", *old.FIELDS, "p_holm", "min_leave_one_out"]
    for name in fields:
        info["single_"+name] = single[name]
        info[name] = combined[name]
    for name in old.FIELDS:
        info["vs_checked_"+name] = combined["vs_checked_"+name]
    if row["scope"] == "paragraph":
        info["execution"] = "checked_full_cpu_review" if family == 30 else "checked_replay_cpu_review"
    return info


def assemble(previous, tables):
    previous = list(previous)
    old._group(previous)
    entries = old.index(previous, identity)
    output = {}
    for batch in ("history", *SPLITS):
        current = {}
        for mode in SCOPE:
            records = tables[batch, mode]
            if batch in SPLITS:
                records = [dict(r, cohort=SPLITS[batch]) for r in records]
            current[mode] = old.index(records, identity)
        target = {k for k, row in entries.items() if (
            (row["scope"] == "paragraph" and row["cohort"] != "mini_dev") if batch == "history"
            else row["cohort"] == SPLITS[batch]
        )}
        family = 57 if batch == "history" else 30
        if len(target) != family or any(current[m].keys() != target for m in SCOPE):
            raise ValueError(f"Wrong coverage in {batch}")
        for k in target:
            row = augment(entries[k], current["single"][k], current["combined"][k], family)
            if k in output:
                for name in ("score", "single", "gain", *old.FIELDS, *["single_"+f for f in old.FIELDS]):
                    if not old.close(row[name], output[k][name]):
                        raise ValueError(f"Original mini and history differ for {k} in {name}")
            output[k] = row
    for k in entries.keys()-output.keys():
        r = entries[k]
        if r["scope"] == "paragraph" or r["cohort"] in SPLITS.values():
            raise ValueError("A changed scope was skipped")
        output[k] = dict(r, checked_method=r["method"], checked=r["score"], family="",
                         single="", single_method="")
    rows = [output[identity(r)] for r in previous]
    old._group(rows)
    return rows


def render(rows):
    groups = old._group(rows)
    lines = [
        "# 三款冻结 OCR 的分项结果",
        "",
        "[实验结论](../2026-12-27-miniset.md) · [完整数值和区间](repair-table.csv) · "
        "[方法与覆盖范围](../2026-12-28-all-mini.md) · [前一版本](checked-table.md) · "
        "[历史六种解码](../2026-12-28-all-mini.md#与-6-种早期解码的同图比较)",
        "",
        "每格从左向右为**原读 → 联合方法**。正文另在中间写出**只生成一次再按字形和整词复核**的分数。"
        "单行、正文和指定词框的联合方法使用 PP6。公式和表格只用原 VLM。全部分数乘 100，箭头标明指标方向。"
        "† 只标前两批中联合方法相对原读的改善或下降，表示在各自的 30 项来源组交换检验内做 Holm 校正后 p < 0.05。",
        "",
        "原 mini 与开发 mini 使用相同的判断规则，都参与过开发。同一图像可能出现在多个批次。"
        "去掉两边重叠文档后另见[原清单 353 张](repair-lock-distinct-combined.csv)和"
        "[开发清单 367 张](repair-dev-distinct-combined.csv)。不同批次的结果不相加。",
        "",
        "Omni 为 OmniDocBench，Real5 为屏摄图。正文与公式 Edit 按页，TEDS 按表。CHAOS 只查目标词出现，"
        "另见[相邻位置](repair-audit-words.csv)和[指定字母](repair-audit-letters.csv)。"
        "HME 为 OCRBench 手写公式，指定词框按去空白后全文匹配。CSV 的 gain 正值表示进步，区间为原指标方向。",
    ]
    for title, cohorts in old.SECTIONS_ALL.items():
        lines.extend(["", "## "+title, "",
                      "| 批次 | 数据与指标 | 数量 | Paddle 1.8 | Paddle 1.6 | OvisOCR3 |",
                      "|---|---|---:|---:|---:|---:|"])
        for cohort in cohorts:
            for key, group in sorted(groups.items()):
                if key[0] != cohort:
                    continue
                r = group[MODELS[0]]
                name = (WORDS[cohort][0]+" 全对 ↑" if cohort in WORDS else
                        NAMES[r["dataset"]]+" "+METRICS[r["metric"]])
                n = str(r["n"]) + (f' 框 / {r["spans"]} 词' if r["spans"] else "")
                cells = [f"`{cohort}`", name, n]
                for m in MODELS:
                    v = group[m]
                    scores = [v["baseline"]]
                    if r["scope"] == "paragraph":
                        scores.append(v["single"])
                    tag = "†" if cohort in SPLITS.values() and float(v["p_holm"]) < .05 else ""
                    cells.append(rates(*scores, v["score"])+tag)
                lines.append("| "+" | ".join(cells)+" |")
    return "\n".join(lines)+"\n"

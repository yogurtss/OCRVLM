"""One native comparison per model and task, without pooling overlapping cohorts."""

from collections import Counter, defaultdict
from math import isclose, isfinite

from ..interventions.revised_review import METHODS
from . import revisions
from .evidence_tables import MODELS
from .minisets import KEY, LINES
from .miniset_table import METRICS, NAMES, SECTIONS, rates


SCOPE_METHODS = dict(METHODS, paragraph="checked")
FIELDS = "delta ci_low ci_high wins losses changed rescued harmed".split()
SECTIONS_ALL = {
    "原 375 张和另 391 张开发图": ("mini", "mini_dev"),
    "单行": (*LINES, "cells"),
    "历史合集和同页其他区块": ("archive", "sibling_blocks"),
    **{k: v for k, v in SECTIONS.items() if "mini" not in v},
    "指定词框": tuple(revisions.WORDS),
}
TOTALS = dict(revisions.SIZES, mini_dev=391, sibling_blocks=103)
DEV_COUNTS = {
    "VisCGEC": {"text": 90}, "CHAOS-Bench": {"text": 88},
    "Synthetic control": {"text": 48, "table": 33},
    "OmniDocBench": {"text": 44, "table": 13, "formula": 9},
    "Real5-OmniDocBench": {"text": 44, "table": 13, "formula": 9},
}


def close(a, b):
    return isclose(float(a), float(b), rel_tol=0, abs_tol=1e-12)


def key(row):
    return tuple(row[k] for k in revisions.ID)


def index(rows, id_fn):
    groups = {}
    for row in rows:
        k = id_fn(row)
        if k in groups:
            raise ValueError(f"Duplicate summary for {k}")
        groups[k] = row
    return groups


def _same(a, b, fields):
    for k in fields:
        if a[k] != b[k] and (k not in FIELDS or not close(a[k], b[k])):
            raise ValueError(f"Mismatch in {k} for {key(a)}")


def _final(row, method, score, paired, execution, prefix="", *, spaced="", probability=""):
    if method != SCOPE_METHODS[row["scope"]]:
        raise ValueError("Unexpected final method")
    effects = {k: paired[prefix+k] for k in FIELDS}
    if not close(float(score) - float(row["baseline"]), effects["delta"]):
        raise ValueError("Wrong score direction or baseline")
    low, high = float(effects["ci_low"]), float(effects["ci_high"])
    if not (isfinite(low) and isfinite(high) and low <= high):
        raise ValueError("Invalid interval")
    wins, losses, changed, rescued, harmed = (int(effects[k]) for k in FIELDS[3:])
    if (not 0 <= rescued <= wins or not 0 <= harmed <= losses or
            not wins + losses <= changed <= int(row["n"])):
        raise ValueError("Impossible case counts")
    sign = 1 if row["direction"] == "up" else -1
    return {**{k: row.get(k, "") for k in (*revisions.ID, "scope", "n", "groups", "spans", "metric",
                                           "direction", "baseline", "previous_method", "previous",
                                           "review", "revised")},
            "spaced": spaced, "method": method, "score": score, "execution": execution,
            **effects, "gain": sign * float(effects["delta"]), "p_holm": probability}


def paragraphs(previous, earlier, current):
    """Verify the original, review, revision and intermediate endpoints before merging."""
    def paired_by_method(rows):
        return index((r for r in rows if r["reference"] == "baseline"), lambda r: (key(r), r["method"]))

    old, new = paired_by_method(earlier), paired_by_method(current)
    targets = {k for k, method in new if method == "checked"}
    if (any(k not in targets for k, _ in [*old, *new]) or
            {k for k in targets if k[0] != "sibling_blocks"} != set(previous)):
        raise ValueError("Mismatched paragraph coverage")
    for k in sorted(targets):
        try:
            baseline = new[k, "baseline"]
            final = new[k, "checked"]
            mid = new[k, "spaced_check"]
            arms = [old[k, t] for t in ("baseline", "review", "block_check", "spaced_check")]
        except KeyError as exc:
            raise ValueError(f"Missing paragraph arm {exc}") from exc
        metric = baseline["metric"]
        for r in [*arms, mid, final]:
            _same(baseline, r, revisions.COUNTS)
            if not close(r[metric], float(baseline[metric]) + float(r["delta"])):
                raise ValueError("Unmatched paragraph reference")
        if not close(mid[metric], arms[-1][metric]):
            raise ValueError("Two-pass comparison changed")
        row = dict(baseline, scope="paragraph", baseline=baseline[metric], review=arms[1][metric],
                   revised=arms[2][metric], direction="up" if metric == "visible_rate" else "down")
        if k in previous:
            historical = previous[k]
            _same(historical, row, (*revisions.COUNTS, "direction"))
            if any(not close(historical[name], row[name]) for name in ("baseline", "review", "revised")):
                raise ValueError("Historical endpoint changed")
            row = historical
        elif not close(arms[0][metric], row["baseline"]):
            raise ValueError("Unmatched sibling control")
        yield _final(row, final["method"], final[metric], final, "changed_verified", spaced=mid[metric])


def _merge_direct(old, current, cohort):
    """One new full read, or a direct replication of the older summary on exactly the same crops."""
    if cohort not in ("mini", "mini_dev"):
        raise ValueError("Invalid mini table")
    _same(old, current, ("model", "dataset", "task", "metric", "scope", "method"))
    row = dict(old, cohort=cohort, n=current["n"], groups=current["groups"], baseline=current["baseline"])
    if old["scope"] != "paragraph" and not close(current["spaced"], current["score"]):
        raise ValueError("Non-paragraph changed between versions")
    if cohort == "mini":
        _same(old, current, ("n", "groups", *FIELDS))
        fields = ["score", "baseline"] + (["spaced"] if old["scope"] == "paragraph" else [])
        if any(not close(old[k], current[k]) for k in fields):
            raise ValueError("Direct mini score changed")
    else:
        if int(current["n"]) != DEV_COUNTS[old["dataset"]][old["task"]]:
            raise ValueError("Unexpected development sample size")
        row.update(previous_method="", previous="", revised="", review="",
                   spans="102" if old["metric"] == "visible_rate" else "")
    result = _final(row, current["method"], current["score"], current, "direct_full",
                    spaced=current["spaced"] if old["scope"] == "paragraph" else "",
                    probability=current["p_holm"])
    if not close(result["gain"], current["gain"]) or not 0 <= float(result["p_holm"]) <= 1:
        raise ValueError("Invalid direct statistics")
    return result


def assemble(history, earlier, current, lock, dev):
    history = list(history)
    revisions._index(history, complete=True)
    fixed = [r for r in history if r["scope"] != "paragraph"]
    prior = index((r for r in history if r["scope"] == "paragraph"), key)
    rows = list(paragraphs(prior, earlier, current))
    rows.extend(_final(r, r["revised_method"], r["revised"], r, "same_"+r["execution"],
                       "vs_baseline_") for r in fixed)

    def task(r):
        return r["dataset"], r["task"], r["model"]

    mini = index((r for r in rows if r["cohort"] == "mini"), task)
    output = [r for r in rows if r["cohort"] != "mini"]
    for cohort, values in (("mini", lock), ("mini_dev", dev)):
        measured = index(values, task)
        if measured.keys() != mini.keys() or len(measured) != 30:
            raise ValueError("Incomplete direct measurements")
        output.extend(_merge_direct(mini[k], r, cohort) for k, r in measured.items())
    _group(output)
    return output


def _group(rows):
    groups = defaultdict(dict)
    for r in rows:
        k = tuple(r[f] for f in KEY)
        if r["model"] in groups[k]:
            raise ValueError(f"Repeated reader in {k}")
        groups[k][r["model"]] = r
    totals = Counter()
    for k, entries in groups.items():
        if set(entries) != set(MODELS):
            raise ValueError(f"Missing reader in {k}")
        first = entries[MODELS[0]]
        for row in entries.values():
            _same(first, row, ("n", "groups", "spans", "metric", "direction", "method", "scope"))
        totals[k[0]] += int(first["n"])
    covered = Counter(name for cohorts in SECTIONS_ALL.values() for name in cohorts)
    if totals != TOTALS or len(groups) != 78 or covered != dict.fromkeys(TOTALS, 1):
        raise ValueError("Unexpected miniset coverage")
    return groups


def render(rows):
    groups = _group(rows)
    out = [
        "# 三款冻结模型在各批图上的最终对照",
        "",
        "[主要发现](../2026-12-27-miniset.md) · [全精度、逐图得失和区间](checked-table.csv) · "
        "[方法和范围](../2026-12-28-checked.md) · [中间版本](revisions.md) · "
        "[单图及批量命令](../../EVIDENCE_RUNS.md)",
        "",
        "每格为**原读 → 上轮方法 → 当前组合**，分数乘 100。上轮指单行的 `cover_lines` 和"
        "文档的 `document_fusion`。横线表示该批缺少可比较的上轮成绩。每种范围都有固定的读法。"
        "单行、正文和单个词用冻结的 PP6 辅助，公式、表格沿用单模型读法。"
        "整张图现成的裁剪范围由调用者提供。不同批次、原图和屏摄图可能重叠，不相加。",
        "",
        "前两批从原图逐个生成。其余批次的正文使用候选记录复算，全部相对两步词图改变的图重新推理核对。"
        "其余范围与修订版使用同一输出。原读和组合版在原 375 张上还与分项重算交叉核验。"
        "† 只对这两批各自的 30 项标记，表示相对原读按来源组做双侧配对交换并经 Holm 校正后 p < 0.05。"
        "其他批次不作此标记。两批都用于开发，这个校正不覆盖方法选择。",
        "",
        "正文和公式 Edit 按页平均，表格 TEDS 按区域平均。CHAOS 按目标拼写在段内的出现率计分，"
        "不能反映框外文字质量。词框按去空白后全文匹配。HME 指 OCRBench 手写公式，"
        "`hme_all` 包括 `hme_dev` 和 `hme_check`。CSV 的 gain 正值表示进步，delta 与区间保留指标原方向。",
    ]
    for title, cohorts in SECTIONS_ALL.items():
        out.extend(["", "## " + title, "",
                    "| 批次 | 数据与指标 | 数量 | Paddle 1.8 | Paddle 1.6 | OvisOCR3 |",
                    "|---|---|---:|---:|---:|---:|"])
        for cohort in cohorts:
            for k, entries in sorted(groups.items()):
                if k[0] != cohort:
                    continue
                r = entries[MODELS[0]]
                label = (revisions.WORDS[cohort][0] + " 全对 ↑" if cohort in revisions.WORDS else
                         NAMES[r["dataset"]] + " " + METRICS[r["metric"]])
                n = str(r["n"]) + (f' 框 / {r["spans"]} 词' if r["spans"] else "")
                cells = [f"`{cohort}`", label, n]
                for m in MODELS:
                    line = entries[m]
                    tag = "†" if line["p_holm"] != "" and float(line["p_holm"]) < .05 else ""
                    cells.append(rates(line["baseline"], line["previous"], line["score"]) + tag)
                out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"

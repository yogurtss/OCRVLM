"""Report two fixed sets of actions on the very same inputs, with paired effects."""

from collections import Counter, defaultdict
from math import isclose

from ..interventions import revised_review, scope_review
from .evidence_tables import MODELS
from .minisets import EXPECTED, HIGHER, KEY, LINES, LOWER, PAIR, _matched
from .miniset_table import METRICS, NAMES, SECTIONS, WORD_ROWS, rates

WORDS = {f"{suite}_{kind}": (label, n) for suite, kind, label, n in WORD_ROWS}
SIZES = {**EXPECTED, "cells": 508, **{k: n for k, (_, n) in WORDS.items()}}
ID = (*KEY, "model")
COUNTS = ("n", "groups", "metric", "pages", "spans", "chars")
PAIR_FIELDS = (*PAIR, "perfect")


def _key(row):
    return tuple(row[k] for k in ID)


def _pairs(row, name):
    return {f"{name}_{k}": row[k] for k in PAIR_FIELDS}


def _check_same(left, right):
    for key in COUNTS:
        if str(left.get(key, "")) != str(right.get(key, "")):
            raise ValueError(f"Unmatched {key} in {_key(left)}")


def _record(old, records):
    scope = old["scope"]
    before, after = scope_review.METHODS[scope], revised_review.METHODS[scope]
    if before != old["method"]:
        raise ValueError(f"Unexpected review action for {_key(old)}")
    metric = old["metric"]
    if metric not in HIGHER | LOWER | {"accuracy"} or old["direction"] != (
        "down" if metric in LOWER else "up"
    ):
        raise ValueError("Unexpected native metric or direction")
    if not isclose(float(old["score"]) - float(old["baseline"]), float(old["delta"]), abs_tol=1e-10):
        raise ValueError("Inconsistent fixed effect")
    if after == before:
        if records:
            raise ValueError("Identical actions must share one output")
        base = old
        pair = dict.fromkeys(PAIR_FIELDS, 0)
        pair.update(base_perfect=old["perfect"], perfect=old["perfect"])
        execution = "identical"
    else:
        ref = "review" if scope == "paragraph" else before
        fixed = _matched(records, ref, "baseline")
        base = _matched(records, after, "baseline")
        pair = _matched(records, after, ref)
        _check_same(old, fixed)
        _check_same(old, base)
        _check_same(old, pair)
        if any(not isclose(float(a), float(b), abs_tol=1e-10) for a, b in [
            (old["baseline"], records["baseline", "baseline"]["score"]),
            (old["score"], fixed["score"]),
            *((old[k], fixed[k]) for k in ("perfect", "base_perfect", "wins", "losses", "changed")),
        ]):
            raise ValueError(f"Fixed scores do not match at {_key(old)}")
        if old["cohort"] in LINES:
            if base.get("direct") not in {"0", "1"}:
                raise ValueError("Missing grid provenance")
            execution = "direct" if base["direct"] == "1" else "replay"
            if old["cohort"] == "grid_check" and execution != "direct":
                raise ValueError("Grid cohort requires direct predictions")
        else:
            execution = {"paragraph": "block_check", "line": "direct", "word": "word_reads"}[scope]
    return {
        **{k: old.get(k, "") for k in (*ID, "scope", *COUNTS, "direction", "baseline",
                                      "previous_method", "previous", "pp6")},
        "review_method": before, "review": old["score"], "revised_method": after,
        "revised": base["score"], "execution": execution,
        **_pairs(base, "vs_baseline"), **_pairs(pair, "vs_review"),
    }


def _additional(records):
    raw = records["baseline", "baseline"]
    word = raw["cohort"] in WORDS
    scope = "word" if word else "line"
    fixed = _matched(records, scope_review.METHODS[scope], "baseline")
    previous = "" if word else "cover_lines"
    for method in (["ctc_only"] if word else ["cover_lines", "ctc_only"]):
        _matched(records, method, "baseline")
    return dict(
        fixed, scope=scope, direction="down" if raw["metric"] == "cer" else "up",
        previous_method=previous,
        previous=records["baseline", previous]["score"] if previous else "",
        baseline=raw["score"], pp6=records["baseline", "ctc_only"]["score"],
    )


def assemble(frozen, results, *, complete=True):
    """Join inspection tables only after matching scores, denominators and paired counts."""
    groups = defaultdict(dict)
    for row in results:
        pair = row["reference"], row["method"]
        if pair[1] not in {"baseline", "cover_lines", "ctc_only", "review", "block_check",
                           "grid_fields", "spanning_fields", "confirmed_insert", "gap_once"}:
            continue
        if pair[0] not in {"baseline", "review", "spanning_fields", "confirmed_insert"}:
            continue
        key = _key(row)
        if pair in groups[key] or int(row.get("dropped", 0)):
            raise ValueError(f"Duplicate or partial scores in {key}")
        groups[key][pair] = dict(row, score=row[row["metric"]])
    fixed = {}
    for r in frozen:
        if r["cohort"] in LINES and r["method"] == "spanning_line":
            continue
        key = _key(r)
        if key in fixed or key[0] not in EXPECTED:
            raise ValueError(f"Repeated or unexpected fixed scores {key}")
        fixed[key] = r
    output = []
    try:
        for key, group in groups.items():
            if key[0] in WORDS or key[0] == "cells":
                fixed[key] = _additional(group)
        for key, old in fixed.items():
            output.append(_record(old, groups.pop(key, {})))
    except KeyError as exc:
        raise ValueError(f"Missing score in {key} for {exc}") from exc
    if groups:
        raise ValueError(f"Unexpected comparisons: {next(iter(groups))}")
    _index(output, complete)
    return output


def _index(scores, complete):
    groups = defaultdict(dict)
    for r in scores:
        key = _key(r)
        cohort, *_, model = key
        group = groups[key[:-1]]
        if model in group or cohort not in SIZES:
            raise ValueError(f"Duplicate or unexpected key {key}")
        if group:
            other = next(iter(group.values()))
            _check_same(other, r)
            if any(r[k] != other[k] for k in ("scope", "direction", "review_method",
                                              "revised_method", "pp6")):
                raise ValueError(f"Different settings for {key}")
        group[model] = r
    totals = Counter()
    for key, group in groups.items():
        if set(group) != set(MODELS):
            raise ValueError(f"Incomplete set of readers in {key}")
        totals[key[0]] += int(group[MODELS[0]]["n"])
    if not totals or totals != (SIZES if complete else {k: SIZES[k] for k in totals}):
        raise ValueError(f"Incomplete revision coverage {totals}")
    return groups


def render(scores):
    groups = _index(scores, complete=True)
    out = [
        "# 修订前后逐项对照",
        "",
        "[主要发现](../2026-12-27-miniset.md) · [修订依据](../2026-12-27-revision.md) · "
        "[配对数据和区间](revisions.csv) · [固定版与单模型对照](minisets.md)",
        "",
        "各列依次为**原读 → 上版 → 固定版 → 修订版**。横线表示没有可比的上版成绩。"
        "所有得分均乘 100，箭头表示优化方向。上版指单行 `cover_lines` 和已有的"
        "两版 Paddle 区块方法 `document_fusion`。固定版和修订版按请求范围选择方法。"
        "修订版改了单行、整段和词框，保留公式与表格的输出。词框修订版增加 PP6，"
        "其余两种范围在两版中都使用 PP6。各批次可能含相同页面、文本或图片，不能合并。",
        "",
        "正文与公式 Edit 按页平均，表格 TEDS 按区域平均。CHAOS 区块的分母为可见目标词数，"
        "表中列出区块数及目标词数。指定词框按去空白后完全匹配计分，保留标点和大小写。"
        "字母和数字对照来自 FUNSD，异常词框来自 CHAOS-Bench。"
        "`hme_all` 为两个 HME 批次合计。详细 CSV 按原始单位给出修订版减原读、修订版减固定版的"
        "差值、按组配对的 95% 区间、改好改坏数、全对得失及文本改变数。区间未按多重比较调整。",
    ]
    sections = {"单行": (*LINES, "cells"), **SECTIONS, "指定词框": tuple(WORDS)}
    for title, cohorts in sections.items():
        out.extend(["", "## " + title, "",
                    "| 批次 | 数据与指标 | 样本数 | Paddle 1.8 | Paddle 1.6 | OvisOCR3 |",
                    "|---|---|---:|---:|---:|---:|"])
        for cohort in cohorts:
            for key, group in sorted(groups.items()):
                if key[0] != cohort:
                    continue
                r = group[MODELS[0]]
                label = (WORDS[cohort][0] + " 全对 ↑" if cohort in WORDS else
                         NAMES[r["dataset"]] + " " + METRICS[r["metric"]])
                size = str(r["n"]) + (f' 框 / {r["spans"]} 词' if r["spans"] else "")
                cells = [f"`{cohort}`", label, size]
                for model in MODELS:
                    item = group[model]
                    cells.append(rates(*(item[k] for k in ("baseline", "previous", "review", "revised"))))
                out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"

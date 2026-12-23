"""Score each edited span, preserving the clean control and the poem as the cluster."""

import pandas as pd
from scipy.stats import false_discovery_control

from ..config import read, save
from ..experiments.case import evaluate
from ..metrics.statistics import interval


def paired_effects(swaps, cfg):
    if not cfg["print"]["shuffled_context"]:
        return []
    wide = swaps.pivot(index=["poem", "size", "position"], columns="context", values="restored")
    if wide.isna().any().any():
        raise ValueError("Missing paired context")
    delta = wide["original"] - wide["shuffled"]
    effects = [
        dict(
            size=int(size),
            **interval(part.groupby("poem").mean(), cfg["print"]["bootstrap"], cfg["seed"]),
        )
        for size, part in delta.groupby("size")
    ]
    tested = [r for r in effects if r["p"] is not None]
    if tested:
        for row, q in zip(tested, false_discovery_control([r["p"] for r in tested])):
            row["q"] = float(q)
    return effects


def size_effect(swaps, cfg):
    contrast = cfg["print"].get("size_contrast")
    if not contrast:
        return None
    a, b = contrast
    original = swaps[swaps.context == "original"]
    wide = original.pivot(index=["poem", "position"], columns="size", values="restored")
    delta = wide[a] - wide[b]
    if delta.isna().any():
        raise ValueError("Missing paired size")
    return dict(
        sizes=contrast,
        **interval(delta.groupby("poem").mean(), cfg["print"]["bootstrap"], cfg["seed"]),
    )


def summarize(df, cfg):
    swaps = df[df.condition == "swap"].copy()
    normal = df[df.condition == "normal"]
    swaps["control_exact"] = swaps.reference.map(normal.set_index("sample_id").exact)
    if swaps.control_exact.isna().any():
        raise ValueError("Missing normal control")
    groups = []
    for (size, context), part in swaps.groupby(["size", "context"]):
        base = normal[(normal["size"] == size) & (normal.context == context)]
        valid = part[part.status != "unaligned"]
        matched = valid[valid.control_exact]
        groups.append(
            dict(
                size=int(size),
                context=context,
                poems=int(part.poem.nunique()),
                normal=len(base),
                normal_exact=int(base.exact.sum()),
                swaps=len(part),
                aligned=len(valid),
                faithful=int(part.faithful.sum()),
                other=int(part.other.sum()),
                restored=int(part.restored.sum()),
                unaligned=int(part.unaligned.sum()),
                srr=float(valid.restored.mean()) if len(valid) else None,
                srr_lower=float(part.restored.mean()),
                matched_n=len(matched),
                matched_srr=float(matched.restored.mean()) if len(matched) else None,
            )
        )
    return dict(
        groups=groups,
        paired_original_minus_shuffled=paired_effects(swaps, cfg),
        paired_size_difference=size_effect(swaps, cfg),
    )


def report(root, cfg, rows, fingerprint):
    from ..experiments.print_study import verify_prediction

    files = {p.stem: p for p in (root / "predictions").glob("*.json")}
    expected = {r["sample_id"] for r in rows}
    if set(files) != expected:
        raise ValueError(
            f"Incomplete run: {len(expected - set(files))} missing, {len(set(files) - expected)} extra"
        )
    predictions = []
    revision = None
    inputs = {r["sample_id"]: r["gt"] for r in rows}
    for row in rows:
        result = read(files[row["sample_id"]])
        revision = revision or result["revision"]
        verify_prediction(result, row, fingerprint, revision)
        swapped = row["condition"] == "swap"
        prior = inputs[row["reference"]] if swapped else row["gt"]
        score = evaluate(row["gt"], prior, result["output"], [row["start"]] if swapped else [])
        spans = score.pop("spans")
        predictions.append(
            dict(
                **row,
                **score,
                grid=result["grid"],
                prior=prior,
                status=spans[0]["status"] if spans else "baseline",
            )
        )
    df = pd.DataFrame(predictions)
    stats = summarize(df, cfg)
    df.to_parquet(root / "transcriptions.parquet", index=False)
    df[df.status == "restored"].to_csv(root / "restorations.csv", index=False)
    save(
        root / "results.json",
        dict(**stats, images=len(rows), revision=revision, design=fingerprint),
    )
    lines = [
        "# 中文印刷体换位对照",
        "",
        f"共 {len(rows)} 张图。权重版本 `{revision}`。",
        "",
        "| 像素字号 | 语境 | 对照整句正确 | 换位保留 | 恢复 / 对齐 | 未对齐 | 恢复率下界 |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for g in stats["groups"]:
        lines.append(
            f"| {g['size']} | {g['context']} | {g['normal_exact']}/{g['normal']} | "
            f"{g['faithful']} | {g['restored']}/{g['aligned']} | {g['unaligned']} | {g['srr_lower']:.2%} |"
        )
    if contrast := stats["paired_size_difference"]:
        a, b = contrast["sizes"]
        lines.extend(
            [
                "",
                f"原语境下 {a} px 减 {b} px 的恢复率下界差为 "
                f"{contrast['mean'] * 100:+.2f} 个百分点，共 {contrast['n']} 首。",
            ]
        )
    lines.extend(
        [
            "",
            "打乱语境时，恢复指目标两字回到换位前的局部顺序。"
            "同一诗句的字号和位置共享文本，按诗聚类。恢复率下界以全部预设位置为分母。"
            "只看对照图整句正确的敏感性分析和配对差异见 [统计结果](results.json)。",
            "",
            "[恢复样本](restorations.csv) · [逐图记录](transcriptions.parquet)",
        ]
    )
    (root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print(root / "summary.md")

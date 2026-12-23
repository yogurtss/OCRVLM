from pathlib import Path
import os
import pandas as pd

from ..config import read, save


def report(root, data):
    state = read(root / "run_manifest.json")
    model = state["config"]["model"]
    stages = state["stages"]
    info = read(root / "model_info.json") if (root / "model_info.json").exists() else {}
    label = "Toy 合成计算图" if model["model_id"] == "toy" else model["model_id"]
    lines = [
        f"# OCR 机制实验 · {label}",
        "",
        f"- 运行目录 `{root}`，随机种子 {state['config']['seed']}",
        f"- 模型已加载 {state.get('model_loaded', False)}，设备 {model['device']}，精度 {model['dtype']}",
        f"- 权重版本 `{state.get('revision')}`，权重冻结 {info.get('frozen')}",
        f"- 数据指纹 `{state['data_hash']}`，环境与配置见 [运行记录](run_manifest.json)",
        f"- 模型能力 `{info.get('capabilities')}`",
        "",
        "| 阶段 | 状态 | 秒 | 峰值显存 MiB |",
        "|---|---|---:|---:|",
    ]
    complete = {}
    for name in state["config"]["experiments"]:
        rec = stages.get(name, {})
        peak = round(rec["peak_bytes"] / 2**20, 1) if "peak_bytes" in rec else "—"
        lines.append(
            f"| {name} | {rec.get('status', '未运行')} | {rec.get('seconds', '—')} | {peak} |"
        )
        if rec.get("status") == "complete":
            complete[name] = rec["results"]
    for name, rec in stages.items():
        if rec.get("error"):
            lines.extend(["", f"**{name} 失败** `{rec['error']}`"])
    if "behavior" in complete:
        b = complete["behavior"]
        lines += [
            "",
            "## 基线",
            "",
            f"有效四图组 {b['eligible']}，机制子集 {b['selected']}。排除统计 `{b['exclusions']}`。",
            f"目标单字裁剪正确率 {b['crop_accuracy']}。裁剪改变了输入分辨率和上下文。",
            "",
            "| 条件 | 图数 | 完全一致 | 平均 CER | 恢复 / 对齐 / 扰动 | SRR | SRR 下界 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for kind in ("quartet", "normal", "swap"):
            r = b[kind]
            lines.append(
                f"| {kind} | {r['n']} | {r['exact']:.3f} | {r['cer']:.4f} | "
                f"{r['restored']} / {r['aligned']} / {r['changed']} | {r['srr']} | {r['srr_lower']} |"
            )
        df = pd.read_parquet(root / "behavior/transcriptions.parquet")
        lines += ["", "| 图像 | GT | 贪心转录 | 冲突 M |", "|---|---|---|---:|"]
        for row in df.head(6).itertuples():
            link = Path(os.path.relpath(data / row.image, root)).as_posix()
            margin = getattr(row, "M", None)
            lines.append(
                f"| ![]({link}) | {row.gt} | {row.output} | {margin if pd.notna(margin) else '—'} |"
            )
        if b["eligible"]:
            effects = pd.read_parquet(root / "behavior/contrasts.parquet")
            lines += [
                "",
                f"组均值 `{effects[['beta_V', 'beta_P', 'gamma']].mean().round(4).to_dict()}`",
            ]
    figures = dict(
        exp1="layer_curves.png", exp2="heatmap.png", exp3="head_maps.png", exp4="circuit.svg"
    )
    for stage, figure in figures.items():
        if stage not in complete:
            continue
        stats = complete[stage]
        lines += ["", f"## {stage}", "", f"`{stats}`", "", f"![{stage}]({stage}/{figure})"]
        if stage == "exp1":
            lines += [
                "",
                f"{stats['conflicts']} 个冲突样本中有 {stats['flips']} 个出现持续翻转。中间层可以随后恢复。",
            ]
        if stage == "exp3":
            ablation = pd.read_parquet(root / "exp3/ablation_results.parquet")
            summary = ablation.groupby(["factor", "method", "control"]).delta_gt.mean().round(4)
            lines += ["", "按组干预后的平均 GT 分数变化", "", "```text", summary.to_string(), "```"]
        if stage == "exp4":
            lines += [
                "",
                "[留出集验证](exp4/heldout_validation.json) · [候选路径与区间](exp4/circuit_edges.json)",
                "节点中介与单边效应分别记录。同层 head → MLP 只覆盖一种局部路径。",
            ]
    lines += [
        "",
        "## 解读边界",
        "",
        "统计按模板族聚类。小样本用于工程验收，无法推出总体效应。"
        "图像上下文和解码前缀分别替换时，混合状态可能偏离自然分布。测试结果见项目实验记录或运行目录中的 pytest 输出。",
    ]
    if model["model_id"] == "toy":
        lines += ["", "Toy 的视觉和先验通路由代码指定，所有数值仅用于验证实现。"]
    (root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    save(root / "results.json", complete)
    print(root / "summary.md")

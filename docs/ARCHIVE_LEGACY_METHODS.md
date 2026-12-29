# 历史方法归档索引（Legacy Methods Archive）

本仓库 `dev` 分支已于 **2026-12-29** 切换为以 **CRVC（Circuit- & Rule-Verified Conflict Calibration）+ 官方端到端 Layout+VLM 评测** 为主线。此前探索过的全部免训练/对比解码/传统字形规则方法均已**无损归档**至独立 Git 分支与历史记录文档，供论文消融与负对照引用。

---

## 一、Git 归档分支

| 归档分支 | 对应历史状态 | 包含内容 |
|---|---|---|
| `archive/legacy-dev-20261229` | 切换前原 `dev` 分支（`bf1405e`） | 早期多方法批量评测矩阵（`scripts/run_matrix.py`）、HNCD v1/v2、HNSD LoRA 自蒸馏、BVCE-C3E、OACD、DS-DCD、静态选头门控、OmniDocBench v1.6 块级矩阵 |
| `archive/frozen-classical-20261229` | 2026-12-26 至 2026-12-29 完整探索快照 | 冻结权重多读者融合（`span_fusion` / `cover_lines` / PP-OCRv6 联合复核）、传统字形 DP 字符切分与三视图打分（`classical_*` / `glyph_paths.py` / `visual_decode.py`）、跨任务差分视觉证人探针、分词边界与缓存组因果实验全套脚本与记录 |

查看归档代码或切出复现：

```bash
git log --oneline archive/legacy-dev-20261229 -n 5
git show archive/frozen-classical-20261229:docs/records/2026-12-28-classical-results.md
```

---

## 二、已归档方法与实证结论（论文负对照 / 动机支撑）

| 方法类别 | 核心思路 | 实测结论与归档原因 |
|---|---|---|
| **静态选头门控 / 激活压制**<br>(`mitigation.py`) | 常驻压制或门控抑制晚层改写注意力头 | 清晰冲突图有效，但 40 张重模糊正常图上 Paddle 1.6/1.8 分别少读对 7/12 张，正面暴露 **Perception-vs-Prior Trade-off**。 |
| **图像加噪对比解码**<br>(`HNCD v1/v2`, `VCD`, `BVCE-C3E`) | 构造水平邻域/二维滤波退化图做 logits 对比解码 | 在贪心基线和真实手写（VisCGEC / CASIA）上净退化，与 NeurIPS 2026 对比解码反思结论一致；保留作负对照。 |
| **传统字形路径 + 冻结 VLM 复核**<br>(`classical_*`, `glyph_paths.py`, `visual_decode.py`) | 投影分行 + 4 字体 DP 字符切分 + 三视图打分 | 合成英文错拼与 CHAOS-Bench 有效，但在 **OmniDocBench / Real5 上 Edit 收益为 0.000**（192 块中仅 5–7 块产生假阳性候选），且在未见字体 `Bahnschrift` 上出现 `still → stilt` 误改；同时贡献了**“真实生成路径 vs 重编码路径符号反转”**的关键机制反例。 |
| **冻结双读者融合**<br>(`span_fusion`, `cover_lines` + PP-OCRv6) | 冻结 PaddleOCR-VL 与冻结 PP-OCRv6 分歧位点复核 | 在干净手写短行有效，但需要维护第二个独立 OCR 模型、增加推理开销，且难以统一扩展到公式与 2D 复杂表格。 |
| **Track 1 初版（`hard_targeted` / `hard_full`）** | 固定 `focus_weight=8.0` 合成反事实 LoRA + 锚点均匀 CE/KL | 验证了晚层子空间（0.077% 参数）1.00× 零延迟路线的可行性，但依赖人工 `focus_words` 标签，且在 VisCGEC 正常手写行上出现轻微退化（`0.934% → 1.001%`）。现仍保留在 `scripts/track1_train_eval.py` 中作为 **CRVC 的直接消融基线**。 |

---

## 三、当前 `dev` 主线入口

- **训练与块级评测**：[scripts/track1_train_eval.py](file:///home/yogurts/projects/OCRVLM/scripts/track1_train_eval.py)（默认主方法 `crvc_targeted`，支持 `hard_targeted` / `crvc_no_margin` / `hard_early` / `hard_random` / `hard_no_kl` / `crvc_full` 全消融，内置零跳过 OmniDocBench 三模态块级 KL 锚点）
- **官方端到端评测（Layout + VLM，无 CDM）**：[scripts/eval_e2e_benchmarks.py](file:///home/yogurts/projects/OCRVLM/scripts/eval_e2e_benchmarks.py)（自动匹配 `1.6 → PP-DocLayoutV3`、`1.8 → PP-DocLayoutV4`，调用官方 `opendatalab/OmniDocBench` `end2end_eval`、整页 CHAOS-Bench 与官方 VisCGEC 指标）
- **运行手册**：[docs/TRACK1_RUNBOOK.md](file:///home/yogurts/projects/OCRVLM/docs/TRACK1_RUNBOOK.md)

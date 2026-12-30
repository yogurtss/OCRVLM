# CRVC (Circuit- & Rule-Verified Conflict Calibration) Runbook

本手册记录当前 `dev` 主线的完整训练、消融与**官方端到端（Layout + VLM，无 CDM）**评测流程，适用于多架构服务器规模化实验（**PaddleOCR-VL-1.8 / 1.6**、**OvisOCR3**、**OXR-1.0**）。历史对比解码、传统字形外挂等旧方法已归档至 [ARCHIVE_LEGACY_METHODS.md](ARCHIVE_LEGACY_METHODS.md)。

---

## 1. 核心方法概要（CRVC v3，1.00× 零推理延迟）

1. **电路定向参数化（0.077% 参数）**：冻结 ViT、Projector 与早/中层 LLM（保护 Visual-Copy 与 2D 表格格线通路），仅在跨架构机制定位出的**晚层 History-Copy Overwrite 子空间**挂载低秩适配器（Paddle 1.8：`L12–16`；OvisOCR3：`[15, 19, 23]`；OXR-1.0：`L19–26`）。
2. **三因子动态冲突信用分配（无需 `focus_words` 标注）**：在冲突集（密排反事实 `OO/OX/XO/XX` + 中文形近合词 + 真实手写错字 `VisCGEC Q1_faithful`）上，通过冻结基座参考分布计算 $\alpha_t = g_t \cdot s_t \cdot c_t$：
   - $c_t$：头号竞争错词与真值的对数概率差 $\Delta_t = \max_{v \neq y_t^*}\ell_t^{\text{ref}}(v) - \ell_t^{\text{ref}}(y_t^*)$；
   - $s_t$：预测熵清晰度门控（低熵高冲突重拳纠偏，高熵模糊歧义保留有益先验）；
   - $g_t \in \{0, 1\}$：跨度级确定性排版等价规则门控（屏蔽 LaTeX 数学跨度、HTML 标签与空白定界符，设 $w_t^{\text{CE}}=0, w_t^{\text{KL}}=1$）。
3. **劫持错词 DPO 边界抑制 + 零跳过结构模态纯 KL 锚点（`skipped=0`）**：在活跃冲突位点施加 token 级隐式奖励边界损失压制 $v_t^{\text{rival}}$；对严格隔离的正常/退化真实锚点（从 `full_train_pool.jsonl` 对应的 201 页按块裁切提取 **25 公式 + 25 表格**结构短块 + VisCGEC `Q3_degraded_normal` 60 行）施加**纯前向 KL 分布锁（`kl_only=True`，默认 `anchor_kl_weight=0.35`）**，避免印刷正文纯 KL 与反事实校准打架。
4. **合并推理**：训练后执行 `merge_and_unload()`，推理期严格 **1.00× 原生贪心解码**。

---

## 2. 本地官方端到端 Pilot 实测汇总（PaddleOCR-VL-1.8 + PP-DocLayoutV4，无 CDM）

30 对严格留出配对整页（含全部 3 页留出 `fuzzy_scan`、6 页高难退化页、16 页表格、13 页公式）+ 50 页整页 CHAOS-Bench + 180 行 VisCGEC（[runs/e2e_v3_30p/e2e_summary.json](../runs/e2e_v3_30p/e2e_summary.json)）：

| 官方端到端指标（1.00× 原生贪心） | 冻结基座 `baseline` | `hard_targeted` (L12–16) | **`crvc_targeted` (L12–16, `skipped=0`)** |
|---|---:|---:|---:|
| **OmniDoc Clear · Overall (无 CDM) ↑** | 96.49 | 96.66 | **96.67** |
| **OmniDoc Clear · Text↓ / Formula↓ / Table TEDS↑** | 2.276 / 7.333 / 99.069 | **2.263** / 6.834 / 99.066 | 2.288 / **6.815** / **99.101** |
| **Real5 屏摄 · Overall (无 CDM) ↑** | 94.99 | 95.89 | **95.97** (**+0.98**) |
| **Real5 屏摄 · Text↓ / Formula↓ / Table TEDS↑** | 4.622 / 6.902 / 96.491 | **4.585** / 6.902 / 99.155 | 4.605 / **6.652** / **99.172** |
| **Real5 屏摄 · Reading Order↓ / `fuzzy_scan`↓** | 18.256 / 3.857 | **18.256** / **3.700** | **18.256** / **3.700** |
| **CHAOS-Bench 50 页整页 E2E 召回 ↑（改写 ↓）** | 20.75% (22, 改写 80) | **30.19%** (32, 改写 70) | **29.25%** (31, **改写 70**) |
| **VisCGEC 官方 Corpus CER↓ / Char Acc↑ / F1↑** | 1.430 / 94.168 / 98.865 | 1.408 / 93.882 / 98.887 | **1.254** / **95.643** / **98.997** |
| **VisCGEC Faithful 召回↑ / Normal CER↓** | 86.76% / 0.934% | 91.18% / 1.001% | **94.12%** / **0.901%** |

---

## 3. 环境准备

```bash
pip install -e '.[dev]'
pip install peft

export OCR_BENCH_ROOT=/path/to/data/benchmarks
export OCR_MODEL_PADDLE18=/path/to/paddleocr-vl-18
export OCR_MODEL_PADDLE16=/path/to/paddleocr-vl-16
export OCR_MODEL_OVISOCR3=/path/to/OvisOCR3
export OCR_MODEL_OXR1=/path/to/OXR-1.0
```

官方端到端评测脚本 `scripts/eval_e2e_benchmarks.py` 使用独立隔离环境（避免与主 `.venv` 依赖冲突）：
- `runs/eval_tools/OmniDocBench` + `runs/eval_tools/omni_venv`（官方 `opendatalab/OmniDocBench` `end2end_eval`，跳过 CDM）
- `runs/eval_tools/layout_venv`（`paddlepaddle` + `paddlex`，支持本地 `PP-DocLayoutV3` / `PP-DocLayoutV4`）

---

## 4. 服务器全量训练、消融与端到端评测命令

### A. 多卡并行训练主方法与全套消融（仅训练、快速落盘 Adapter）

```bash
OUT=runs/crvc_paddle18_full
CUDA_VISIBLE_DEVICES=0 python scripts/track1_train_eval.py --arch paddle --model-path "$OCR_MODEL_PADDLE18" --arms crvc_targeted  --skip-eval --output "$OUT" &
CUDA_VISIBLE_DEVICES=1 python scripts/track1_train_eval.py --arch paddle --model-path "$OCR_MODEL_PADDLE18" --arms crvc_no_margin --skip-eval --output "$OUT" &
CUDA_VISIBLE_DEVICES=2 python scripts/track1_train_eval.py --arch paddle --model-path "$OCR_MODEL_PADDLE18" --arms crvc_full      --skip-eval --output "$OUT" &
CUDA_VISIBLE_DEVICES=3 python scripts/track1_train_eval.py --arch paddle --model-path "$OCR_MODEL_PADDLE18" --arms hard_targeted  --skip-eval --output "$OUT" &
CUDA_VISIBLE_DEVICES=4 python scripts/track1_train_eval.py --arch paddle --model-path "$OCR_MODEL_PADDLE18" --arms hard_early     --skip-eval --output "$OUT" &
CUDA_VISIBLE_DEVICES=5 python scripts/track1_train_eval.py --arch paddle --model-path "$OCR_MODEL_PADDLE18" --arms hard_random    --skip-eval --output "$OUT" &
wait
```

### B. 官方端到端全量评测（Layout + VLM，自动匹配 V3/V4，无 CDM）

```bash
# PaddleOCR-VL-1.8 自动匹配 PP-DocLayoutV4（--n-omni-pages 0 --n-chaos-pages 0 跑全部 291 对留出整页）
python scripts/eval_e2e_benchmarks.py \
  --model-path "$OCR_MODEL_PADDLE18" \
  --layout-model auto \
  --adapters baseline=,hard_targeted="$OUT/hard_targeted/adapter",crvc_targeted="$OUT/crvc_targeted/adapter",crvc_no_margin="$OUT/crvc_no_margin/adapter" \
  --n-omni-pages 0 --n-chaos-pages 0 \
  --output runs/e2e_full_paddle18

# PaddleOCR-VL-1.6 自动匹配 PP-DocLayoutV3
python scripts/eval_e2e_benchmarks.py \
  --model-path "$OCR_MODEL_PADDLE16" \
  --layout-model auto \
  --adapters baseline=,crvc_targeted=runs/crvc_paddle16_full/crvc_targeted/adapter \
  --n-omni-pages 0 --n-chaos-pages 0 \
  --output runs/e2e_full_paddle16
```

### C. 跨架构复现（OvisOCR3 & OXR-1.0）

```bash
# OvisOCR3 (Qwen3.5 Hybrid)
CUDA_VISIBLE_DEVICES=0 python scripts/track1_train_eval.py \
  --arch ovis --model-path "$OCR_MODEL_OVISOCR3" \
  --eval-mode full --arms baseline,hard_targeted,crvc_targeted,crvc_no_margin \
  --output runs/crvc_ovis_full

# OXR-1.0 (Qwen3)
CUDA_VISIBLE_DEVICES=1 python scripts/track1_train_eval.py \
  --arch oxr --model-path "$OCR_MODEL_OXR1" \
  --eval-mode full --arms baseline,hard_targeted,crvc_targeted,crvc_no_margin \
  --output runs/crvc_oxr_full
```

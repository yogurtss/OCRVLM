# CRVC (Circuit- & Rule-Verified Conflict Calibration) Runbook

本手册记录当前 `dev` 主线的完整训练、消融与**官方端到端（Layout + VLM，无 CDM）**评测流程，适用于多架构服务器规模化实验（**PaddleOCR-VL-1.8 / 1.6**、**OvisOCR3**、**OXR-1.0**）。历史对比解码、传统字形外挂等旧方法已归档至 [ARCHIVE_LEGACY_METHODS.md](ARCHIVE_LEGACY_METHODS.md)。

---

## 1. 核心方法概要（CRVC，1.00× 零推理延迟）

1. **机制完备的电路定向参数化（0.077%–0.218% 参数）**：冻结 ViT、Projector 与早层 LLM（锁死 2D 表格格线与底层视觉编码），按微调后机制审计（[scripts/diagnose_post_crvc_mechanism.py](../scripts/diagnose_post_crvc_mechanism.py)）结果提供梯度递进的电路档位：
   - `crvc_targeted`（Paddle `L12–16 Attn`，`0.077%`）：极轻晚层注意力校准；
   - `crvc_midlate`（Paddle `L8–16 Attn`，`0.138%`）：中晚层 Visual-to-BPE 注意力校准；
   - `crvc_circuit`（Paddle `L12–17 Attn + L13/15/17 MLP`，`0.157%`）：纳入微调后审计定位出的 `L17` 与晚层 MLP 覆写放大器；
   - `crvc_circuit_mid`（Paddle `L8–17 Attn + L13/15/17 MLP`，`0.218%`）：中晚层注意力 + 晚层 MLP 终审器全回路校准。
2. **三因子动态冲突信用分配（无需 `focus_words` 标注）**：在扩容零泄漏冲突集（词长分层 720 条英文密排反事实 + 240 条中文 2/4 字 BPE 合词反事实（多 CJK 字体，与评测集零重合）+ 132 条真实手写错字 `VisCGEC Q1_faithful`）上，通过冻结基座参考分布计算 $\alpha_t = g_t \cdot s_t \cdot c_t$：
   - $c_t$：头号竞争错词与真值的对数概率差 $\Delta_t = \max_{v \neq y_t^*}\ell_t^{\text{ref}}(v) - \ell_t^{\text{ref}}(y_t^*)$；
   - $s_t$：预测熵清晰度门控（低熵高冲突重拳纠偏，高熵模糊歧义保留有益先验）；
   - $g_t \in \{0, 1\}$：跨度级确定性排版等价规则门控（屏蔽 LaTeX 数学跨度、HTML 标签与空白定界符，设 $w_t^{\text{CE}}=0, w_t^{\text{KL}}=1$）。
3. **劫持错词 DPO 边界抑制 + 结构模态纯 KL 锚点**：在活跃冲突位点施加 token 级隐式奖励边界损失压制 $v_t^{\text{rival}}$；对严格隔离的正常/退化真实锚点（从 `full_train_pool.jsonl` 对应的 201 页按块裁切提取 **40 公式 + 40 表格**结构短块 + Real5 风格退化增广 + VisCGEC `Q3_degraded_normal` 108 行）施加**纯前向 KL 分布锁（`kl_only=True`，默认 `anchor_kl_weight=0.35`）**，共 1,280 条/轮。
4. **合并推理**：训练后执行 `merge_and_unload()`，推理期严格 **1.00× 原生贪心解码**。

---

## 2. 本地官方端到端 Pilot 实测汇总（PaddleOCR-VL-1.8 + PP-DocLayoutV4，无 CDM）

30 对严格留出配对整页（含全部 3 页留出 `fuzzy_scan`、6 页高难退化页、16 页表格、13 页公式）+ 50 页整页 CHAOS-Bench + 180 行 VisCGEC（[runs/e2e_v3_30p/e2e_summary.json](../runs/e2e_v3_30p/e2e_summary.json)）：

| 官方端到端指标（1.00× 原生贪心） | 冻结基座 `baseline` | `hard_targeted` (0.077%) | `crvc_targeted` (0.077%) | `crvc_midlate` (0.138%) | **`crvc_circuit`**<br>*(0.157%)* | **`crvc_circuit_mid`**<br>*(0.218%)* |
|---|---:|---:|---:|---:|---:|---:|
| **OmniDoc Clear · Overall (无 CDM) ↑** | 96.49 | 96.66 | **97.00** (+0.51) | 96.72 (+0.23) | 96.68 (+0.19) | 96.80 (+0.31) |
| **OmniDoc Clear · Text↓ / Form↓ / TEDS↑** | 2.276 / 7.333 / 99.069 | **2.263** / 6.834 / 99.066 | 2.267 / **5.917** / 99.182 | 2.267 / 6.803 / **99.230** | 2.264 / 6.899 / 99.202 (TEDS-S 100%) | 2.274 / 6.508 / 99.188 (TEDS-S 100%) |
| **OmniDoc Clear · `fuzzy_scan` (n=3) ↓** | 3.221 | 3.221 | **3.221** | 3.291 | **3.221** | 3.291 |
| **Real5 屏摄 · Overall (无 CDM) ↑** | 94.99 | 95.89 | 95.98 (+0.99) | 95.70 (+0.71) | **96.25** (**+1.26**) | 95.76 (+0.77) |
| **Real5 屏摄 · Text↓ / Form↓ / TEDS↑** | 4.622 / 6.902 / 96.491 | **4.585** / 6.902 / 99.155 | 4.602 / 6.640 / **99.169** | 4.749 / 6.652 / 98.504 | 4.650 / **5.735** / 99.131 | 4.623 / 6.640 / 98.531 |
| **CHAOS-Bench 50 页 E2E 召回 ↑（改写 ↓）** | 20.75% (22, rw 80) | 30.19% (32, rw 70) | 33.02% (35, rw 67) | 35.85% (38, rw 64) | 34.91% (37, rw 65) | **43.40%** (46, **rw 55**) |
| **VisCGEC Corpus CER↓ / F1↑ / FRec↑** | 1.430 / 98.865 / 86.76% | 1.408 / 98.887 / 91.18% | 1.298 / 98.975 / 89.71% | **1.166** / 99.107 / 92.65% | 1.430 / 98.996 / **95.59%** | **1.166** / **99.162** / **95.59%** |
| **VisCGEC Faithful CER↓ / Normal CER↓** | 2.393% / 0.934% | 2.199% / 1.001% | 1.940% / 0.967% | 1.682% / **0.901%** | 2.264% / 1.001% | **1.488%** / 1.001% |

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

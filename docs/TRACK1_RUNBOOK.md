# CRVC (Circuit- & Rule-Verified Conflict Calibration) Runbook

本手册记录当前 `dev` 主线的完整训练、消融与**官方端到端（Layout + VLM，无 CDM）**评测流程，适用于多架构服务器规模化实验（**PaddleOCR-VL-1.8 / 1.6**、**OvisOCR3**、**OXR-1.0**）。历史对比解码、传统字形外挂等旧方法已归档至 [ARCHIVE_LEGACY_METHODS.md](ARCHIVE_LEGACY_METHODS.md)。

---

## 1. 核心方法概要（CRVC，1.00× 零推理延迟）

1. **机制完备的电路定向参数化（0.077%–0.218% 参数）**：冻结 ViT、Projector 与早层 LLM（锁死 2D 表格格线与底层视觉编码），按微调后机制审计（[scripts/diagnose_post_crvc_mechanism.py](../scripts/diagnose_post_crvc_mechanism.py)）结果提供梯度递进的电路档位：
   - `crvc_targeted`（Paddle `L12–16 Attn`，`0.077%`）：极轻晚层注意力校准；
   - `crvc_midlate`（Paddle `L8–16 Attn`，`0.138%`）：中晚层 Visual-to-BPE 注意力校准；
   - `crvc_circuit`（Paddle `L12–17 Attn + L13/15/17 MLP`，`0.157%`）：纳入微调后审计定位出的 `L17` 与晚层 MLP 覆写放大器；
   - `crvc_circuit_mid`（Paddle `L8–17 Attn + L13/15/17 MLP`，`0.218%`）：中晚层注意力 + 晚层 MLP 终审器全回路静态合并校准；
   - `crvc_vcgate`（同上 + 视觉置信度两级 Token 动态门控，`0.248%`，[vc_gate.py](../src/ocr_mech/interventions/vc_gate.py)）：在正常/表格/公式/重模糊区域自动关闭忠实分支（回退冻结基座保留语言先验），在清晰冲突位点动态开启，并支持单套权重推理期 `@tau=` / `@override=` 连续调节。
2. **三因子动态冲突信用分配（无需 `focus_words` 标注）**：在扩容零泄漏冲突集（词长分层 720 条英文密排反事实 + 240 条中文 2/4 字 BPE 合词反事实（多 CJK 字体，与评测集零重合）+ 132 条真实手写错字 `VisCGEC Q1_faithful`）上，通过冻结基座参考分布计算 $\alpha_t = g_t \cdot s_t \cdot c_t$：
   - $c_t$：头号竞争错词与真值的对数概率差 $\Delta_t = \max_{v \neq y_t^*}\ell_t^{\text{ref}}(v) - \ell_t^{\text{ref}}(y_t^*)$；
   - $s_t$：预测熵清晰度门控（低熵高冲突重拳纠偏，高熵模糊歧义保留有益先验）；
   - $g_t \in \{0, 1\}$：跨度级确定性排版等价规则门控（屏蔽 LaTeX 数学跨度、HTML 标签与空白定界符，设 $w_t^{\text{CE}}=0, w_t^{\text{KL}}=1$）。
3. **劫持错词 DPO 边界抑制 + 100% 合成结构模态纯 KL 锚点（零 OmniDocBench / Real5 训练数据）**：在活跃冲突位点施加 token 级隐式奖励边界损失压制 $v_t^{\text{rival}}$；对无官方 train/test 划分的评测榜单（**OmniDocBench、Real5、CHAOS-Bench**）**严格零使用其任何图像**——结构 KL 锚点全部由本地合成 **40 张数学公式图 + 40 张有框/三线中英表格图**（含 40% Real5 风格退化增广）替代，真实手写仅使用具备官方划分的 **VisCGEC 官方 `train/` 集**（剔除 `valid/`、`test/` 及 `server_vis.jsonl`），施加纯前向 KL 分布锁（`kl_only=True`，默认 `anchor_kl_weight=0.35`）。
4. **合并推理**：训练后执行 `merge_and_unload()`，推理期严格 **1.00× 原生贪心解码**。

---

## 2. 本地官方端到端 Pilot 实测汇总（PaddleOCR-VL-1.8 + PP-DocLayoutV4，无 CDM）

30 对严格留出配对整页（含全部 3 页留出 `fuzzy_scan`、6 页高难退化页、16 页表格、13 页公式）+ 50 页整页 CHAOS-Bench + 180 行 VisCGEC（[runs/e2e_v3_30p/e2e_summary.json](../runs/e2e_v3_30p/e2e_summary.json)）：

| 官方端到端指标（1.00× 原生贪心） | 冻结基座 `baseline` | `hard_targeted` (0.077%) | `crvc_targeted` (0.077%) | **`crvc_circuit`**<br>*(0.157%)* | **`crvc_circuit_mid`**<br>*(0.218%)* | `crvc_lens_mid`<br>*(+L13 Lens 消融)* |
|---|---:|---:|---:|---:|---:|---:|
| **OmniDoc Clear · Overall (无 CDM) ↑** | 96.49 | 96.66 | 97.00 (+0.51) | 96.68 (+0.19) | 96.80 (+0.31) | **97.10** (**+0.61**) |
| **OmniDoc Clear · Text↓ / Form↓ / TEDS↑** | 2.276 / 7.333 / 99.069 | **2.263** / 6.834 / 99.066 | 2.267 / 5.917 / 99.182 | 2.264 / 6.899 / **99.202** (TEDS-S 100%) | 2.274 / 6.508 / 99.188 (TEDS-S 100%) | 2.274 / **5.607** / 99.194 (TEDS-S 100%) |
| **OmniDoc Clear · `fuzzy_scan` (n=3) ↓** | 3.221 | 3.221 | **3.221** | **3.221** | 3.291 | 3.291 |
| **Real5 屏摄 · Overall (无 CDM) ↑** | 94.99 | 95.89 | 95.98 (+0.99) | **96.25** (**+1.26**) | 95.76 (+0.77) | 94.81 (−0.18) |
| **Real5 屏摄 · Text↓ / Form↓ / TEDS↑** | 4.622 / 6.902 / 96.491 | **4.585** / 6.902 / 99.155 | 4.602 / 6.640 / **99.169** | 4.650 / **5.735** / 99.131 | 4.623 / 6.640 / 98.531 | 4.694 / 6.914 / 96.025 |
| **CHAOS-Bench 50 页 E2E 召回 ↑（改写 ↓）** | 20.75% (22, rw 80) | 30.19% (32, rw 70) | 33.02% (35, rw 67) | 34.91% (37, rw 65) | **43.40%** (46, **rw 55**) | 35.85% (38, rw 64) |
| **VisCGEC Corpus CER↓ / F1↑ / FRec↑** | 1.430 / 98.865 / 86.76% | 1.408 / 98.887 / 91.18% | 1.298 / 98.975 / 89.71% | 1.430 / 98.996 / **95.59%** | **1.166** / **99.162** / **95.59%** | 1.254 / 99.085 / 94.12% |
| **VisCGEC Faithful CER↓ / Normal CER↓** | 2.393% / 0.934% | 2.199% / 1.001% | 1.940% / 0.967% | 2.264% / 1.001% | **1.488%** / 1.001% | 1.811% / 0.967% |

### 单套 `VC-Gate` 权重的推理期连续可控对比（0.248% 参数）

| 工作模式（同一套 `crvc_vcgate` 权重） | OmniDoc Clear Overall ↑ | Real5 Overall ↑ (Table TEDS↑) | CHAOS 50 页 E2E ↑ (rw↓) | VisCGEC Corpus CER↓ / Faithful CER↓ / Normal CER↓ |
|---|---:|---:|---:|---|
| `tau=0.0` *(精确冻结基座 · 强语言先验)* | 96.49 | 94.99 (96.491%) | 20.75% (rw 80) | 1.430% / 2.393% / **0.934%** |
| **`tau=3.0` *(自动动态门控 · 综合最优平衡)*** | **96.97 (+0.48)** | **95.85 (+0.86, TEDS 99.147%)** | **43.40% (rw 53)** | **1.276%** / **1.617%** / 1.101% |
| `hard=1.0` *(强忠实稽核模式 · 门控常开)* | **97.32 (+0.83)** | **96.31 (+1.32, TEDS 99.125%)** | **45.28% (rw 49)** | 1.827% / 2.717% / 1.368% *(手写无先验退化)* |

> **机制消融发现（`crvc_circuit_mid` vs `crvc_lens_mid`）**：强行在 `L13` 加 `lens_weight=0.5` 将训练期 `M_13` 压到 `-7.75`，虽首次把跨任务 `L12→L13` 跳变从 `+4.91` 压低至 `+3.95` 并把 OmniDoc Clear 推到全历史最高 `97.10`（Formula Edit `5.607%`），但过度改写了 `L12` 视觉读出通路（`L12 Abl_A` 由 `+1.17` 翻转为 `-0.49`，192 头电路相关 `ρ` 降至 `0.645`），导致 Real5 屏拍退化表格 TEDS 回落（`98.53% → 96.03%`）且整页 CHAOS 回落至 `35.85%`。因此 **`crvc_circuit_mid`（不破坏 `L12/L13` 共用正常阅读电路，由中晚层注意力 + 晚层 MLP 协同条件抵消）仍是端到端综合最优主方案**。

### 100% 零 OmniDocBench 训练本地验证（纯合成 80 条公式/表格 KL 锚点 + 181 行严格零泄漏 VisCGEC）

原始结果见 [runs/e2e_zero_omni_30p/e2e_summary.md](../runs/e2e_zero_omni_30p/e2e_summary.md)（训练阶段 **0 张 OmniDocBench / Real5 / CHAOS 图像**，`skipped=0`）：

| 模型版本（零 OmniDoc 训练） | Omni Clear (30p) ↑ | Real5 Screen (30p) ↑ | **官方合并 Doc All (60p) ↑** | CHAOS (50p) ↑ (rw↓) | 181 行零泄漏 VisCGEC CER↓ / FRec↑ / FCER↓ / Norm↓ |
|---|---:|---:|---:|---:|---|
| 冻结基座 `baseline` | 96.49 | 94.99 | **95.74** | 20.75% (80) | 2.110% / 81.48% / 3.059% / 1.391% |
| `crvc_targeted` *(0.077%)* | **96.95 (+0.46)** | **95.97 (+0.98)** | **96.46 (+0.72)** | 26.42% (71) | **1.630%** / 83.33% / 2.280% / 1.138% |
| **`crvc_vcgate` (`tau=1.0 / 1.5`)** *(0.248%)* | — | — | — | — | **1.630%** (`τ=1.0`, Norm **1.096%**) · **FRec 84.26% / FCER 2.225%** (`τ=1.5`) |
| **`crvc_vcgate` (`tau=3.0`)** *(0.248%)* | 96.84 (+0.35, **TEDS 99.275%**) | 95.90 (+0.91) | **96.37 (+0.63)** | **44.34% (51)** | 2.398% / 81.48% / 2.670% / 2.191% |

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

## 4. 服务器全量训练、消融与完全对齐的全数据集端到端评测命令

> **本地 vs. 服务器划分与严格零污染策略**：
> - **数据纯净性**：训练阶段 **0 张 OmniDocBench / Real5 / CHAOS 图片**（仅合成公式/表格 KL 锚点 + 合成中英反事实 + VisCGEC 官方 `train/` 集）。因此 OmniDocBench、Real5、CHAOS-Bench 全量评测均为 **100% 严格 Zero-Shot**，VisCGEC 严格遵循官方 `train → test` 划分。
> - **本地开发/冒烟**：保持默认 `--eval-scope paired --n-omni-pages 30 --n-chaos-pages 50`（30 对高难分层页 + 50 页 CHAOS + 181 行 VisCGEC 留出集）。
> - **服务器端全量评测**：传入 **`--eval-scope full`**，自动在**全部 100% 官方全量集**上运行官方端到端评测（不含 CDM）：
>   - **OmniDocBench Clear**：磁盘上全部官方页面（本地 662 页；服务器完整镜像全部 1,355 / 1,651 页，100% Zero-Shot）
>   - **Real5-OmniDocBench Screen-Photography**：磁盘上全部官方页面（全部 448+ 页，100% Zero-Shot）
>   - **官方合并全文档集 `doc_all_e2e`**：`Clear + Real5` 全部页面联合跑官方 `end2end_eval`
>   - **CHAOS-Bench Full-Page E2E**：全部 **500 页**（100% Zero-Shot，训练词表已剔除全部 500 页目标词）
>   - **VisCGEC Official**：自动切换 `--viscgec-split official_test`，评测官方 `testset.json` 全部 **246 行**（`Visual_image/test/`）
>   - 评测结束自动输出分数据集精度、官方合并全文档精度（`Doc All (Pooled)`）、全基准宏平均（`All-4 Macro`）与文档-忠实平衡总分（`Balanced Doc+Faith`）至 `<output>/e2e_summary.json` 与 `<output>/e2e_summary.md`。

### A. 多卡并行训练主方法与全套消融（仅训练、快速落盘 Adapter）

```bash
OUT=runs/crvc_paddle18_full
CUDA_VISIBLE_DEVICES=0 python scripts/track1_train_eval.py --arch paddle --model-path "$OCR_MODEL_PADDLE18" --arms crvc_vcgate       --skip-eval --output "$OUT" &
CUDA_VISIBLE_DEVICES=1 python scripts/track1_train_eval.py --arch paddle --model-path "$OCR_MODEL_PADDLE18" --arms crvc_circuit_mid  --skip-eval --output "$OUT" &
CUDA_VISIBLE_DEVICES=2 python scripts/track1_train_eval.py --arch paddle --model-path "$OCR_MODEL_PADDLE18" --arms crvc_circuit      --skip-eval --output "$OUT" &
CUDA_VISIBLE_DEVICES=3 python scripts/track1_train_eval.py --arch paddle --model-path "$OCR_MODEL_PADDLE18" --arms crvc_targeted     --skip-eval --output "$OUT" &
CUDA_VISIBLE_DEVICES=4 python scripts/track1_train_eval.py --arch paddle --model-path "$OCR_MODEL_PADDLE18" --arms hard_targeted     --skip-eval --output "$OUT" &
CUDA_VISIBLE_DEVICES=5 python scripts/track1_train_eval.py --arch paddle --model-path "$OCR_MODEL_PADDLE18" --arms crvc_no_margin    --skip-eval --output "$OUT" &
wait
```

### B. 服务器端全量端到端评测（Layout + VLM，自动匹配 V3/V4，无 CDM，支持多卡并行共享输出目录）

```bash
E2E_OUT=runs/e2e_full_paddle18
# 1. 先单进程预生成并缓存全部版面检测框（仅需一次，供多卡共享）
python scripts/eval_e2e_benchmarks.py --model-path "$OCR_MODEL_PADDLE18" --layout-model auto \
  --eval-scope full --adapters baseline= --output "$E2E_OUT"

# 2. 其余各臂可多卡并行写入同一 E2E_OUT（每臂原子落盘 arm_summary.json 并自动合并总表 e2e_summary.md）
CUDA_VISIBLE_DEVICES=0 python scripts/eval_e2e_benchmarks.py --model-path "$OCR_MODEL_PADDLE18" --layout-model auto \
  --eval-scope full --adapters "crvc_vcgate_tau1=$OUT/crvc_vcgate/adapter@tau=1.0" --output "$E2E_OUT" &
CUDA_VISIBLE_DEVICES=1 python scripts/eval_e2e_benchmarks.py --model-path "$OCR_MODEL_PADDLE18" --layout-model auto \
  --eval-scope full --adapters "crvc_vcgate_tau15=$OUT/crvc_vcgate/adapter@tau=1.5" --output "$E2E_OUT" &
CUDA_VISIBLE_DEVICES=2 python scripts/eval_e2e_benchmarks.py --model-path "$OCR_MODEL_PADDLE18" --layout-model auto \
  --eval-scope full --adapters "crvc_vcgate_tau3=$OUT/crvc_vcgate/adapter@tau=3.0" --output "$E2E_OUT" &
CUDA_VISIBLE_DEVICES=3 python scripts/eval_e2e_benchmarks.py --model-path "$OCR_MODEL_PADDLE18" --layout-model auto \
  --eval-scope full --adapters "crvc_circuit_mid=$OUT/crvc_circuit_mid/adapter" --output "$E2E_OUT" &
CUDA_VISIBLE_DEVICES=4 python scripts/eval_e2e_benchmarks.py --model-path "$OCR_MODEL_PADDLE18" --layout-model auto \
  --eval-scope full --adapters "crvc_targeted=$OUT/crvc_targeted/adapter" --output "$E2E_OUT" &
CUDA_VISIBLE_DEVICES=5 python scripts/eval_e2e_benchmarks.py --model-path "$OCR_MODEL_PADDLE18" --layout-model auto \
  --eval-scope full --adapters "hard_targeted=$OUT/hard_targeted/adapter" --output "$E2E_OUT" &
wait

# PaddleOCR-VL-1.6 自动匹配 PP-DocLayoutV3（同样使用 --eval-scope full）
python scripts/eval_e2e_benchmarks.py --model-path "$OCR_MODEL_PADDLE16" --layout-model auto \
  --eval-scope full \
  --adapters baseline=,crvc_circuit_mid=runs/crvc_paddle16_full/crvc_circuit_mid/adapter,"crvc_vcgate_tau3=runs/crvc_paddle16_full/crvc_vcgate/adapter@tau=3.0" \
  --output runs/e2e_full_paddle16
```

### C. 跨架构全量端到端复现（OvisOCR3 & OXR-1.0，自动 `layout=none` 整页直出）

```bash
# OvisOCR3 (Qwen3.5 Hybrid)
CUDA_VISIBLE_DEVICES=0 python scripts/track1_train_eval.py --arch ovis --model-path "$OCR_MODEL_OVISOCR3" \
  --arms crvc_circuit_mid,crvc_vcgate,hard_targeted --skip-eval --output runs/crvc_ovis_full
CUDA_VISIBLE_DEVICES=0 python scripts/eval_e2e_benchmarks.py --arch ovis --model-path "$OCR_MODEL_OVISOCR3" \
  --layout-model auto --eval-scope full \
  --adapters baseline=,hard_targeted=runs/crvc_ovis_full/hard_targeted/adapter,crvc_circuit_mid=runs/crvc_ovis_full/crvc_circuit_mid/adapter,"crvc_vcgate_tau3=runs/crvc_ovis_full/crvc_vcgate/adapter@tau=3.0" \
  --output runs/e2e_full_ovis

# OXR-1.0 (Qwen3)
CUDA_VISIBLE_DEVICES=1 python scripts/track1_train_eval.py --arch oxr --model-path "$OCR_MODEL_OXR1" \
  --arms crvc_circuit_mid,crvc_vcgate,hard_targeted --skip-eval --output runs/crvc_oxr_full
CUDA_VISIBLE_DEVICES=1 python scripts/eval_e2e_benchmarks.py --arch oxr --model-path "$OCR_MODEL_OXR1" \
  --layout-model auto --eval-scope full \
  --adapters baseline=,hard_targeted=runs/crvc_oxr_full/hard_targeted/adapter,crvc_circuit_mid=runs/crvc_oxr_full/crvc_circuit_mid/adapter,"crvc_vcgate_tau3=runs/crvc_oxr_full/crvc_vcgate/adapter@tau=3.0" \
  --output runs/e2e_full_oxr
```

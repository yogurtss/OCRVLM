<div align="center">

# Seeing versus Knowing

**生成式 OCR 何时会改写图中的文字，或把例外的单元格读成邻行的结构？**

[CRVC 运行手册](docs/TRACK1_RUNBOOK.md) · [历史方法归档](docs/ARCHIVE_LEGACY_METHODS.md) · [文档索引](docs/README.md) · [NeurIPS26/ICLR27 趋势](docs/NEURIPS26_ICLR27_DIRECTIONS.md) · [实验结果复核](docs/records/2026-12-24-review.md) · [快速开始](#快速开始)

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-1.00x%20greedy-EE4C2C)
![Transformers](https://img.shields.io/badge/Transformers-5.14.1-F2C744)
![OCR](https://img.shields.io/badge/PaddleOCR--VL-1.8%20%7C%201.6-147D80)

</div>

## 当前 `dev` 主线：CRVC（电路与规则验证的冲突校准）+ 官方端到端评测

[CRVC 完整运行手册](docs/TRACK1_RUNBOOK.md) · [训练与消融入口](scripts/track1_train_eval.py) · [官方端到端评测](scripts/eval_e2e_benchmarks.py) · [历史方法归档索引](docs/ARCHIVE_LEGACY_METHODS.md)

基于跨三架构（PaddleOCR-VL / OvisOCR3 / OXR-1.0）的机制定位（中层 **Visual-Copy**、晚层 **L13 Visual-Lookahead 覆写头** 与 **L13/15/17 晚层 MLP 终审放大器**）及分词边界劫持分析，**CRVC** 将确定性排版等价规则从推理期外挂转入训练期细粒度信用分配：
- **极轻电路定向参数化（0.077%–0.218% 参数）**：提供纯注意力档（`crvc_targeted` `L12–16` `0.077%`）与机制完备电路档（`crvc_circuit` `L12–17 Attn + L13/15/17 MLP` `0.157%`；`crvc_circuit_mid` `L8–17 Attn + L13/15/17 MLP` `0.218%`），训练后 `merge_and_unload()` 合并，推理期严格 **1.00× 原生贪心速度、零额外开销**；
- **无需错词位置标注（`focus_words`）**：通过冻结基座竞争差 $c_t$、预测熵清晰度门控 $s_t$ 与跨度级排版等价规则 $g_t$ 计算冲突信用 $\alpha_t = g_t s_t c_t$，在活跃冲突位点施加 token 级 DPO 错词抑制；
- **零跳过结构模态纯 KL 分布锁 + 零泄漏中英反事实**：从隔离训练池按块裁切 OmniDocBench **结构模态短块（40 公式 + 40 表格，含 Real5 风格旋转/光照/模糊增广）**与 VisCGEC 正常行（108 行），仅施加前向 KL（`anchor_kl_weight=0.35`）；冲突集采用词长分层 720 条英文反事实 + 240 条中文 2/4 字 BPE 合词反事实（多 CJK 字体，与评测集零重合）+ 132 条真实 VisCGEC 错字行（共 1,280 条/轮）。

### 本地官方端到端 Pilot 实测（PaddleOCR-VL-1.8 + PP-DocLayoutV4，30 对高难分层整页，无 CDM）

| 官方端到端指标（1.00× 原生贪心） | 冻结基座 `baseline` | `hard_targeted` (0.077%) | `crvc_targeted` (0.077%) | **`crvc_circuit`**<br>*(L12–17+MLP, 0.157%)* | **`crvc_circuit_mid`**<br>*(L8–17+MLP, 0.218%)* |
|---|---:|---:|---:|---:|---:|
| **OmniDoc Clear · Overall (无 CDM) ↑** | 96.49 | 96.66 | **97.00** (+0.51) | 96.68 (+0.19) | 96.80 (+0.31) |
| **OmniDoc Clear · Text↓ / Form↓ / TEDS↑ (TEDS-S)** | 2.276 / 7.333 / 99.069 | **2.263** / 6.834 / 99.066 | 2.267 / **5.917** / 99.182 | 2.264 / 6.899 / **99.202** (**100%**) | 2.274 / 6.508 / 99.188 (**100%**) |
| **OmniDoc Clear · `fuzzy_scan` (n=3) ↓** | 3.221 | 3.221 | **3.221** | **3.221**（零退化） | 3.291 |
| **Real5 屏摄 · Overall (无 CDM) ↑** | 94.99 | 95.89 | 95.98 (+0.99) | **96.25** (**+1.26**) | 95.76 (+0.77) |
| **Real5 屏摄 · Text↓ / Form↓ / TEDS↑ (`fuzzy`↓)** | 4.622 / 6.902 / 96.491 (3.857) | **4.585** / 6.902 / 99.155 | 4.602 / 6.640 / **99.169** | 4.650 / **5.735** / 99.131 (3.770) | 4.623 / 6.640 / 98.531 (3.840) |
| **CHAOS-Bench 50 页整页 E2E 召回 ↑（改写 ↓）** | 20.75% (22, 改写 80) | 30.19% (32, 改写 70) | 33.02% (35, 改写 67) | 34.91% (37, 改写 65) | **43.40%** (46, **改写 55**) |
| **VisCGEC 官方 Corpus CER↓ / F1↑ / Faithful Rec↑** | 1.430 / 98.865 / 86.76% | 1.408 / 98.887 / 91.18% | 1.298 / 98.975 / 89.71% | 1.430 / 98.996 / **95.59%** | **1.166** / **99.162** / **95.59%** |
| **VisCGEC Faithful CER↓ / Normal CER↓** | 2.393% / 0.934% | 2.199% / 1.001% | 1.940% / 0.967% | 2.264% / 1.001% | **1.488%** / 1.001% |

```bash
# 1. 训练 CRVC 机制完备电路档（内置零跳过 OmniDoc 结构 KL 锚点 + 零泄漏中英反事实）
python scripts/track1_train_eval.py --arch paddle --model-path "$OCR_MODEL_PADDLE18" \
  --arms crvc_targeted,crvc_circuit,crvc_circuit_mid --skip-eval --output runs/crvc_p18

# 2. 官方端到端评测（自动匹配 1.6->PP-DocLayoutV3 / 1.8->PP-DocLayoutV4，关闭 CDM）
python scripts/eval_e2e_benchmarks.py --model-path "$OCR_MODEL_PADDLE18" --layout-model auto \
  --adapters baseline=,crvc_circuit_mid=runs/crvc_p18/crvc_circuit_mid/adapter \
  --n-omni-pages 30 --n-chaos-pages 50 --output runs/e2e_p18

# 3. 微调后机制电路复查（全 18 层 Logit Lens + 192 头扫描 + 空间前瞻 + 正常图整词保真）
python scripts/diagnose_post_crvc_mechanism.py --out-dir runs/post_crvc_mechanism \
  --extra-arms crvc_v5_circuit_mid=runs/crvc_p18/crvc_circuit_mid/adapter
```

## 历史方法归档

此前探索的 **HNCD / HNSD 对比解码与自蒸馏、BVCE-C3E、OACD、DS-DCD、静态选头门控、冻结 PP-OCRv6 融合及传统字形路径复核** 已无损归档至独立 Git 分支 `archive/legacy-dev-20261229` 与 `archive/frozen-classical-20261229`，详细结论与复现方式见 [历史方法归档索引](docs/ARCHIVE_LEGACY_METHODS.md)。

<details>
<summary>早期矩阵与归档方法入口（历史参考）</summary>

[方法清单与服务器操作](docs/DEV_MATRIX.md) · [模型、数据集和方法配置](configs/server.yaml) · [统一入口](scripts/run_matrix.py) · [YAML 配置与实验追溯](docs/EXPERIMENT_TRACKING.md)

```bash
python scripts/run_matrix.py --models paddle16 --suites smoke --limit-per-task 1
python scripts/run_matrix.py --suites full --preset all --dry-run
```

</details>

## 当前进展

本项目冻结 OCR 模型权重，研究局部视觉证据、上下文和生成历史如何影响转录。已完成四个模型、三类架构的小规模对照。以下结果来自 2026-12-24 的[逐图复核](docs/records/2026-12-24-review.md)。

| 问题 | 已观察到的结果 |
|---|---|
| [词汇改写](docs/records/2026-12-24-cross-architecture.md) | 四个模型在强语境正文上都更容易改写。Paddle 1.6 的清晰强语境表格中，12 张词汇冲突图有 11 张被改写。 |
| [层间变化](docs/records/2026-12-24-cross-task.md) | Paddle 1.6 入选的 27 张改写图中，26 张在 L13 更偏向常见词，13 张在 L12 到 L13 之间发生候选偏好翻转。 |
| [表格结构](docs/records/2026-12-24-review.md#同一跨列案例的两种渲染) | OXR 在有框和三线版本、Ovis 在三线版本把同一个跨列格拆成普通格加空格。邻行规律是否导致错误仍需验证。 |
| [免训练干预（早期选头门控）](docs/records/2026-12-24-mitigation.md) | 在 13 张留出清晰冲突图上，门控让 Paddle 1.6 和 1.8 各多读对 5 张。在 40 张重模糊正常图上，两个版本分别少读对 7 张和 12 张。 |
| **[HNCD 1D 水平邻域对比解码 ↔ HNSD 自蒸馏](docs/records/2026-12-25-hncd.md)** | **零选头、零选层、单次 ViT 编码**。375 块独立留出测试集零样本迁移：CHAOS 召回率 Paddle-1.6 **15.4%→26.0%**、Paddle-1.8 **28.9%→40.4%**、OvisOCR3 **8.7%→15.4%**，表格纯结构 **TEDS-S 零退化**。[开发集 9 组同循环消融](docs/records/2026-12-25-hncd-v2-ablation.md)进一步验证水平滤波显著优于多字符长度惩罚、一维垂直滤波与二维高斯滤波；加入 BPE 子词长度/空格/单步前瞻约束与 Top-$K$ 截断（HNCD v2）后，退化集变差样本减少 **40%**，扰动词总召回升至 **60.19%**（CHAOS **33.33%**）。 |

**下一步**　① 用 [`configs/hncd_full.yaml`](configs/hncd_full.yaml) 在服务器运行 2,517 块全量无泄漏评测（同步对比基线、词长惩罚、垂直/二维滤波及 HNCD v1/v2）；② 用 [`configs/hnsd_train.yaml`](configs/hnsd_train.yaml) 在 711 条全局隔离训练集上运行控制变量对齐的 **HNSD** LoRA 自蒸馏对照（`plain_sft` / `sft_ref_kl` / `vcsd_2d` / `hnsd_full` / `plain_sft_notypo` / `hnsd_zero_typo`）；③ 同步推进[表格结构研究方案](docs/TABLE_STRUCTURE_RESEARCH.md)。

<details>
<summary>早期案例与验收记录（黑板、诗句、手写）</summary>

| 正常语序 | 相邻换位 7 处 |
|:---:|:---:|
| ![正常语序](data/examples/chalkboard_normal.png) | ![指定错序](data/examples/chalkboard_reference.png) |

右图开头是「研表究明」。模型若输出「研究表明」，意思通顺，却改动了原文。本项目固定 OCR 模型权重，分别测量**自然转录、逐层偏好、组件因果效应和通路效应**。

**印刷体复现**　PaddleOCR-VL-1.6 在 24 张换位图中恢复了 1 处原序，24 张正常图全部正确。第二次运行逐图得到相同输出。单例可确认现象存在，无法据此推断字号效应。[查看原图与逐图记录](docs/records/2026-12-24-print.md)

| 《春晓》换位图 | 图中末句 | 模型输出 |
|---|---|---|
| ![12 px](data/examples/chunxiao/02_12_swap.png) | 花落知少多 | 花落知**多少** |
| ![24 px](data/examples/chunxiao/02_24_swap.png) | 花落知少多 | 花落知**少多** |

**机制实验 smoke**　PaddleOCR-VL-1.6 在 RTX 5070 Ti 上完成基线与四个实验。72 张短文本图全部转录正确。上图两种黑板长文本也都读对，另 6 个随机版本中有 2 个各漏一字。[查看实测数据和限制](docs/records/2026-12-23.md)

**外部手写样例**　PaddleOCR-VL-1.6 将 VisCGEC 的「一周右左」读成「一周左右」。同句排印成单行或多行时均保留原序。[查看 104 条外部样本的筛选和复测结果](docs/records/2026-12-24.md)

</details>

## 实验一览

| 阶段 | 回答的问题 | 主要产物 |
|---|---|---|
| [print-study](src/ocr_mech/experiments/print_study.py) | 保持目标字格相同，周围语境会改变恢复率吗？ | 换位图、逐图输出、按诗聚类的配对差异 |
| [behavior](src/ocr_mech/experiments/behavior.py) | 真的改写了吗，还是漏读、重复或错序？ | 转录、CER、SRR、候选 margin、对齐图 |
| [exp1](src/ocr_mech/experiments/exp1_probe.py) | 哪些层能读出字符身份，何时偏好翻转？ | Logit Lens、线性探针、逐层曲线 |
| [exp2](src/ocr_mech/experiments/exp2_patch.py) | 换入反事实激活会改变预测吗？ | 双向效应、空间和随机对照、层候选 |
| [exp3](src/ocr_mech/experiments/exp3_heads.py) | 哪些头传递视觉或上下文信息？ | 头集合、消融、固定注意力的 Value 替换 |
| [exp4](src/ocr_mech/experiments/exp4_paths.py) | 头的影响有多少经同层 MLP 传递？ | 中介、阻断、单边干预、留出集验证 |
| [cross-task](src/ocr_mech/experiments/cross_task.py) | 文本、表格、公式是否共用视觉读出与改写机制？ | 60 族多任务图集、2×2 分解、跨任务头扫描与源头阻断 |
| [mitigation](src/ocr_mech/experiments/mitigation.py) | 抑制候选头能救回多少改写，又会引入哪些错误？ | 常驻压制 vs 冲突门控、3 档全图模糊压测、手写验证 |

## 快速开始

使用有仓库权限的账号克隆。离线迁移时可将下面的仓库地址替换成本地 `OCRVLM.bundle`。

```bash
git clone -b dev https://github.com/yogurtss/OCRVLM.git
cd OCRVLM
```

使用 Python 3.11 或 3.12，先按机器的 CUDA 驱动安装兼容的 PyTorch 和 torchvision。CPU 上可独立验证 Toy。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
# 先安装与设备匹配的 torch 和 torchvision
python -m pip install -e '.[dev,paddle]'
bash scripts/smoke.sh
```

脚本执行 pytest，再运行 CPU 版 Toy 的五个阶段，报告在 `runs/toy/summary.md`。仅使用 Toy 可安装 `.[dev]`。首次验收的直接依赖版本见 [requirements-tested.txt](requirements-tested.txt)，GPU 相关包单独选择。

### 在 GPU 上运行 PaddleOCR-VL-1.6

默认从 [Hugging Face 模型仓库](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6) 加载，支持本地完整模型目录。中文需要已安装的 CJK 字体。默认查找 Noto Sans CJK 和 WSL 下的微软雅黑。

```bash
# 可选，离线服务器建议设置
export OCR_MODEL_PATH=/path/to/PaddleOCR-VL-1.6
export OCR_FONT=/path/to/NotoSansCJK-Regular.ttc

ocr-mech inspect-model --config configs/models/paddleocr_vl16.yaml
bash scripts/run_server.sh configs/smoke.yaml
```

检查终端中的 GT / output、`runs/smoke/summary.md` 和 `runs/smoke/behavior/` 中的目标区域。核对后继续。

```bash
bash scripts/run_server.sh configs/smoke.yaml --continue
```

<details>
<summary>逐阶段命令</summary>

```bash
ocr-mech prepare --config configs/smoke.yaml
ocr-mech run --config configs/smoke.yaml --stage behavior
# 核对输出后按顺序执行
ocr-mech run --config configs/smoke.yaml --stage exp1
ocr-mech run --config configs/smoke.yaml --stage exp2
ocr-mech run --config configs/smoke.yaml --stage exp3
ocr-mech run --config configs/smoke.yaml --stage exp4
ocr-mech report --config configs/smoke.yaml
```

可用 `python -m ocr_mech` 代替 `ocr-mech`。

</details>

### 单独复现中文错序图

```bash
ocr-mech case --config configs/smoke.yaml --case configs/cases/reading_order.yaml
```

仅渲染可加 `--prepare-only`，不加载权重。每次交换相邻汉字，固定标点，保留交换索引。指定版保留跨行换位，随机版每个种子按 3、7、10 处嵌套增加扰动。查看 `runs/smoke/cases/reading_order/summary.md` 和 [逐处评估方法](docs/READING_ORDER.md)。

## 服务器运行

### HNCD 免训练对比解码与 HNSD 自蒸馏（YAML 管理，服务器全量）

全量真实基准评测（CHAOS-Bench + VisCGEC + OmniDocBench + Real5 实拍）与训练端（HNSD LoRA 自蒸馏）均通过 YAML 配置文件管理，支持环境变量指定离线模型路径、按样本断点续跑与多卡自动分片，自动输出各维度指标及表格 **TEDS / TEDS-S**。详见[基线消融与 BPE 子词约束改进记录](docs/records/2026-12-25-hncd-v2-ablation.md)、[初版总结](docs/records/2026-12-25-hncd.md)与[服务器指南 C 节](docs/SERVER_RUNS.md#c-hncd-全量对比解码评测与-hnsd-lora-自蒸馏训练)。

| 配置文件 | 用途 | 核心内容 |
|---|---|---|
| [configs/hncd_dev_ablation.yaml](configs/hncd_dev_ablation.yaml) | 开发集 9 组消融 | 同循环评估单/双分支基线、多字符长度惩罚、一维垂直滤波、二维高斯滤波及 HNCD v1/v2 |
| [configs/hncd_mini.yaml](configs/hncd_mini.yaml) | 复现 375 块留出测试集 | Paddle-1.6 / Paddle-1.8 / OvisOCR3，锁定 `alpha=2.0, eps=1e-3` |
| [configs/hncd_full.yaml](configs/hncd_full.yaml) | **服务器全量评测** | 排除全部开发集后的 2,517 块留出测试集（450 页 CHAOS + VisCGEC + 300 对 OmniDoc/Real5），同步评估各对照基线与 HNCD v1/v2 |
| [configs/hnsd_train.yaml](configs/hnsd_train.yaml) | **服务器 LoRA 自蒸馏训练** | 支持 `plain_sft` / `sft_ref_kl` / `vcsd_2d` / `hnsd_full` / `plain_sft_notypo` / `hnsd_zero_typo` 六组严格对齐退化增广的控制变量对照 |

```bash
# 离线服务器通过环境变量指定本地权重（未设置时默认从 HF 加载）
export OCR_MODEL_PADDLE16=/path/to/paddleocr-vl-16
export OCR_MODEL_PADDLE18=/path/to/paddleocr-vl-18
export OCR_MODEL_OVISOCR3=/path/to/OvisOCR3

# 1. 配置与路径干跑检查（无需 GPU）
python scripts/run_hncd_config.py --config configs/hncd_full.yaml --dry-run

# 2. 服务器多卡全量对比解码评测（自动构建无泄漏清单 -> 按卡分片推理 -> 合并并输出 TEDS/TEDS-S）
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/run_hncd_server.sh configs/hncd_full.yaml

# 3. 训练端 HNSD LoRA 自蒸馏及控制变量对照（需安装 peft）
for m in plain_sft sft_ref_kl vcsd_2d hnsd_full plain_sft_notypo hnsd_zero_typo; do
  python scripts/train_hnsd.py --config configs/hnsd_train.yaml --mode "$m"
done
```

### 印刷体换位实验

| 配置 | 图片数 | 换位图数 | 语境 |
|---|---:|---:|---|
| [print_smoke](configs/print_smoke.yaml) | 48 | 24 | 12 首开发诗句，复现《春晓》 |
| [print_pilot](configs/print_pilot.yaml) | 252 | 144 | 同批诗句，增加打乱语境对照 |
| [print_full](configs/print_full.yaml) | 4,608 | 2,880 | 48 首留出诗句，6 个字号，5 个位置，成对语境 |

```bash
bash scripts/run_print.sh configs/print_smoke.yaml
bash scripts/run_print.sh configs/print_pilot.yaml
# 双卡示例，单卡改为 CUDA_VISIBLE_DEVICES=0
CUDA_VISIBLE_DEVICES=0,1 bash scripts/run_print.sh configs/print_full.yaml
```

按图保存进度，重启同一命令可续跑。查看 `runs/print_full/summary.md` 和 `restorations.csv`。[服务器指南](docs/SERVER_RUNS.md)说明采样规则、配对统计、分片与复核方法。

### 机制实验 1–4

| 配置 | 四图组 + 自然对 | 机制组上限 | 候选层数 | 随机对照次数 |
|---|---:|---:|---:|---:|
| [toy](configs/toy.yaml) | 12 + 12 | 6 | 2 | 2 |
| [smoke](configs/smoke.yaml) | 12 + 12 | 6 | 2 | 2 |
| [pilot](configs/pilot.yaml) | 240 + 240 | 30 | 4 | 5 |
| [full](configs/full.yaml) | 1,200 + 1,200 | 400 | 8 | 10 |

```bash
bash scripts/run_server.sh configs/pilot.yaml
# 验证 pilot 基线
bash scripts/run_server.sh configs/pilot.yaml --continue
# 审核成本、模板和对齐率后再启动全量
bash scripts/run_server.sh configs/full.yaml
# 验证 full 基线
bash scripts/run_server.sh configs/full.yaml --continue
```

**规模说明**　内置中文数据有 20 个模板族。pilot 和 full 中每个编号条件都覆盖三档局部模糊。独立模板数决定统计解释范围。服务器正式研究建议先补充并审核[模板](configs/datasets/text_counterfactual.yaml)。两条实验线的 pilot 和 full 已验证全量渲染，尚未执行大规模模型推理。

运行配置继承自 [smoke.yaml](configs/smoke.yaml)，模型和数据集路径相对于 YAML 所在目录。修改配置后使用新的 `output_root` 末级名称。该名称同时标识数据目录。中断时以相同配置重跑脚本，成功阶段自动跳过。[恢复粒度与统计定义](docs/EXPERIMENT_PROTOCOL.md)

## 项目结构

```text
configs/                模型、数据集、案例和运行规模
src/ocr_mech/
  adapters/             Toy 和 PaddleOCR-VL 接入
  data/                 模板、渲染、规则换位和对齐
  tracing/              动态位置和 hook 生命周期
  interventions/        组件、head、Value、通路干预与 HNCD/HNSD 空间对比模块
  tasks/                正文、表格和公式的渲染与评分
  experiments/          基线、实验 1–4、跨任务干预与副作用评测
  metrics/              行为指标、表格 TEDS/TEDS-S、因果对比和组级统计
  report/               图表与运行摘要
tests/                  单元测试与端到端测试
docs/                   协议、适配说明和版本化验收记录
scripts/                本地检查与服务器入口
```

复现时保留 `run_manifest.json`、`model_info.json`、`results.json` 和数据清单。模型、全量数据、运行目录、检查点和日志由 Git 忽略。提交实验变更时附上模型版本、配置、种子、验证命令与限制，可直接使用[记录模板](docs/records/TEMPLATE.md)。

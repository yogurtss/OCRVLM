<div align="center">

# Seeing versus Knowing

**生成式 OCR 何时会改写图中的文字，或把例外的单元格读成邻行的结构？**

[文档索引](docs/README.md) · [对比解码基线消融与 BPE 约束改进](docs/records/2026-12-25-hncd-v2-ablation.md) · [HNCD/HNSD 初版总结](docs/records/2026-12-25-hncd.md) · [实验结果复核](docs/records/2026-12-24-review.md) · [表格结构研究方案](docs/TABLE_STRUCTURE_RESEARCH.md) · [快速开始](#快速开始) · [服务器指南](docs/SERVER_RUNS.md)

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-frozen%20weights-EE4C2C)
![Transformers](https://img.shields.io/badge/Transformers-5.14.1-F2C744)
![OCR](https://img.shields.io/badge/PaddleOCR--VL-1.6-147D80)

</div>

## 冻结 PaddleOCR-VL 的原文保真研究

[从真实改写到局部复核](docs/records/2026-12-26-frozen-ocr.md) · [ICLR 2027 论文与评审](docs/ICLR27_OCR_METHOD_REVIEW.md) · [本地快速开发与服务器验证](docs/FROZEN_OCR_PROTOCOL.md)

图上写“构买”，模型却抄成“购买”。两个候选的第一个不同 token 可能还没写到争议字，也可能已经带上右边的“买”。在真实手写上交换合词方向，模糊右邻字对首步分差的影响也会反向。

本地先用 PaddleOCR-VL-1.8 跑 `cover_lines` 和 `span_fusion`。冻结 PP-OCRv6 提供另一条读法，在有分歧的位置比较读到同一可见前缀的概率。726 条开发行的行均 CER 从 2.448% 降至 1.994%，救回 42 条全对、损失 3 条。规则固定后新取 192 行，1.217% → 1.099%，救回 5 条，保住 149/149 条原读全对。该批整行二选一为 1.047%，仍是强对照。混排扩展 `document_fusion` 另测表格和公式，分开报告结构、编号和主体。合成图只验证机制，服务器留出集尚未推理。

准备好真实手写行、Paddle 1.8 和 PP-OCRv6 后，日常迭代只需要 [90 行快速验证](docs/FROZEN_OCR_PROTOCOL.md)。改动实现后请用新方法名或新的输出目录，以免复用上一次的预测。

```bash
python scripts/run_matrix.py --models paddle18 --dataset-config configs/datasets/public_eval.yaml \
  --output-root runs/local_fast --suites vis_dev --methods span_fusion,cover_lines
python scripts/audit_cover_lines.py runs/local_fast --models paddle18 --suites vis_dev \
  --output runs/local_fast/comparison.csv --bottlenecks runs/local_fast/misses.csv
```

## dev 分支服务器批量评测

[方法清单与服务器操作](docs/DEV_MATRIX.md) · [模型、数据集和方法配置](configs/server.yaml) · [统一入口](scripts/run_matrix.py) · [YAML 配置与实验追溯](docs/EXPERIMENT_TRACKING.md)

支持 PaddleOCR-VL 1.6 / 1.8、OvisOCR3 和显式启用的本地 OXR-1.0。按模型过滤不兼容的方法，每张 GPU 处理不同样本。安装依赖并设置本地 CJK 字体后，先用合成图检查流程。真实数据与权重需单独准备。

```bash
python scripts/run_matrix.py --models paddle16 --suites smoke --limit-per-task 1
python scripts/run_matrix.py --suites full --preset all --dry-run
CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/run_matrix.py --suites full --preset core
```

用 `OCR_BENCH_ROOT` 指向挂载目录，或复制[带注释的数据 YAML](configs/datasets/server_example.yaml) 设置各套件的路径与保留比例。传 `--ratio 0.1` 按文档组抽取 10%。每次评分在 `runs/server/experiments/<id>/` 归档配置、报告和指标，可用 `summary.csv` 中的实验编号和 SHA-256 核对。

两款 Paddle 模型的 `core` 已包含 [BVCE-C3E](docs/records/2026-12-26-bvce-c3e-unified.md)。传 `--models paddle16,paddle18 --preset bvce` 可批量比较基线、纯似然、全局 BVCE 和 C3E，见[批跑示例与验证指标](docs/DEV_MATRIX.md#bvce-c3e-批量评测)。

[OmniDocBench 1.6 区域评测](docs/DEV_MATRIX.md#omnidocbench-16) 支持 `--suites omnidoc16` 全量运行，也可用 `--suites omnidoc16_10,omnidoc16_50,omnidoc16` 一次报告三个比例。矩阵默认显示分片进度条，支持断点续跑，传 `--no-progress` 可关闭。

[分数据集报告](docs/DEV_MATRIX.md#分数据集查看结果) 在 `summary.md` 中分别展示 OCR、公式、表格和忠实召回指标。Omni 系列按页展示 [Text Edit 和 Formula Edit](docs/DEV_MATRIX.md#指标定义)，保留 CER 对照，跳过 CDM。已有预测可运行 `python scripts/report_matrix.py --output-root runs/server --all` 补表，打开 `runs/server/reports/index.md` 查看。

## 当前进展

本项目冻结 OCR 模型权重，研究局部视觉证据、上下文和生成历史如何影响转录。已完成四个模型、三类架构的小规模对照。以下结果来自 2026-12-24 的[逐图复核](docs/records/2026-12-24-review.md)。

| 问题 | 已观察到的结果 |
|---|---|
| [词汇改写](docs/records/2026-12-24-cross-architecture.md) | 四个模型在强语境正文上都更容易改写。Paddle 1.6 的清晰强语境表格中，12 张词汇冲突图有 11 张被改写。 |
| [层间变化](docs/records/2026-12-24-cross-task.md) | Paddle 1.6 入选的 27 张改写图中，26 张在 L13 更偏向常见词，13 张在 L12 到 L13 之间发生候选偏好翻转。 |
| [表格结构](docs/records/2026-12-24-review.md#同一跨列案例的两种渲染) | OXR 在有框和三线版本、Ovis 在三线版本把同一个跨列格拆成普通格加空格。邻行规律是否导致错误仍需验证。 |
| [免训练干预（早期选头门控）](docs/records/2026-12-24-mitigation.md) | 在 13 张留出清晰冲突图上，门控让 Paddle 1.6 和 1.8 各多读对 5 张。在 40 张重模糊正常图上，两个版本分别少读对 7 张和 12 张。 |
| [HNCD 水平邻域与 HNSD 自蒸馏](docs/records/2026-12-25-hncd.md) | 早期 375 块混合评测中，CHAOS 构造词召回率在 Paddle 1.6 从 15.4% 到 26.0%，在 1.8 从 28.9% 到 40.4%。[同循环消融](docs/records/2026-12-25-hncd-v2-ablation.md)给出 BPE 约束与其他滤波对照。不同历史清单间有文档重叠。 |

**下一步**　优先验证免训练方法。按[冻结评测协议](docs/FROZEN_OCR_PROTOCOL.md)用真实小样本迭代，再做按文档隔离的服务器验证。合成反事实只用于检验机制。保留 HNSD 训练配置供以后做对照。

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

历史混合基准评测（CHAOS-Bench + VisCGEC + OmniDocBench + Real5 实拍）与训练端（HNSD LoRA 自蒸馏）均通过 YAML 配置文件管理，支持环境变量指定离线模型路径、按样本断点续跑与多卡自动分片，自动输出各维度指标及表格 **TEDS / TEDS-S**。详见[基线消融与 BPE 子词约束改进记录](docs/records/2026-12-25-hncd-v2-ablation.md)、[初版总结](docs/records/2026-12-25-hncd.md)与[服务器指南 C 节](docs/SERVER_RUNS.md#c-hncd-全量对比解码评测与-hnsd-lora-自蒸馏训练)。

| 配置文件 | 用途 | 核心内容 |
|---|---|---|
| [configs/hncd_dev_ablation.yaml](configs/hncd_dev_ablation.yaml) | 开发集 9 组消融 | 同循环评估单/双分支基线、多字符长度惩罚、一维垂直滤波、二维高斯滤波及 HNCD v1/v2 |
| [configs/hncd_mini.yaml](configs/hncd_mini.yaml) | 复现 375 块历史评测 | Paddle-1.6 / Paddle-1.8 / OvisOCR3，锁定 `alpha=2.0, eps=1e-3` |
| [configs/hncd_full.yaml](configs/hncd_full.yaml) | **服务器全量评测** | 排除全部开发集后的 2,517 块留出测试集（450 页 CHAOS + VisCGEC + 300 对 OmniDoc/Real5），同步评估各对照基线与 HNCD v1/v2 |
| [configs/hnsd_train.yaml](configs/hnsd_train.yaml) | **服务器 LoRA 自蒸馏训练** | 支持 `plain_sft` / `sft_ref_kl` / `vcsd_2d` / `hnsd_full` / `plain_sft_notypo` / `hnsd_zero_typo` 六组严格对齐退化增广的控制变量对照 |

```bash
# 离线服务器通过环境变量指定本地权重（未设置时默认从 HF 加载）
export OCR_MODEL_PADDLE16=/path/to/paddleocr-vl-16
export OCR_MODEL_PADDLE18=/path/to/paddleocr-vl-18
export OCR_MODEL_OVISOCR3=/path/to/OvisOCR3

# 1. 配置与路径干跑检查（无需 GPU）
python scripts/run_hncd_config.py --config configs/hncd_full.yaml --dry-run

# 2. 服务器多卡全量对比解码评测（按已有配置构建清单 -> 按卡分片推理 -> 合并并输出 TEDS/TEDS-S）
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

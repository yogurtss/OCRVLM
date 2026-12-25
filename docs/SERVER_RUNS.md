# 服务器实验指南

[dev 分支方法清单、数据迁移与多卡批量测试](DEV_MATRIX.md) · [YAML 配置、抽样与实验追溯](EXPERIMENT_TRACKING.md)

[安装与依赖](../README.md#快速开始) · [中文印刷体复现记录](records/2026-12-24-print.md) · [机制实验协议](EXPERIMENT_PROTOCOL.md)

两条实验线共用冻结的 PaddleOCR-VL-1.6。印刷体实验回答「模型是否把看见的错序读回了原序」。实验 1–4 使用单字候选和四图反事实对照，检验模型内部的视觉、语言先验及干预效应。机制结果不能直接解释某句诗的恢复。

## 准备环境

从仓库根目录运行。安装步骤见 [README](../README.md)。使用本地权重时，在生成数据前设置好模型路径，并在整个任务中保持相同路径。

```bash
source .venv/bin/activate
export OCR_MODEL_PATH=/path/to/PaddleOCR-VL-1.6
export HF_HUB_OFFLINE=1
export OCR_FONT=/path/to/msyh.ttc
ocr-mech inspect-model --config configs/models/paddleocr_vl16.yaml
```

本地快照需含权重、配置、分词器和处理器。在线加载时取消前两个环境变量。记录模型版本、Git 提交和字体哈希。开发复现使用微软雅黑，具体版本见[首轮验收记录](records/2026-12-23.md)。服务器可用覆盖语料的全宽 CJK 字体。更换字体会改变像素，结果应单独报告。渲染时会检查字形缺失、字宽、目标可见性和换位区域外的像素变化。

## A　印刷体换位与语境对照

| 配置 | 诗篇 | 字号 px | 每首位置 | 打乱语境 | 总图数 | 换位图 |
|---|---:|---|---:|:---:|---:|---:|
| [print_smoke](../configs/print_smoke.yaml) | 开发 12 | 12、24 | 1 | 否 | 48 | 24 |
| [print_pilot](../configs/print_pilot.yaml) | 开发 12 | 12、16、24 | 2 | 是 | 252 | 144 |
| [print_full](../configs/print_full.yaml) | 留出 48 | 10、12、14、16、20、24 | 5 | 是 | 4,608 | 2,880 |

```bash
# 仅统计设计，无需模型或字体
ocr-mech print-study --config configs/print_full.yaml --mode plan

# 复现与预实验
bash scripts/run_print.sh configs/print_smoke.yaml
bash scripts/run_print.sh configs/print_pilot.yaml

# 正式实验，示例为两张卡。单卡时改为 CUDA_VISIBLE_DEVICES=0
CUDA_VISIBLE_DEVICES=0,1 bash scripts/run_print.sh configs/print_full.yaml
```

脚本默认使用 GPU 0。多卡时先渲染一份数据，再按诗篇索引对卡数取余。每张卡独立加载模型，任一进程失败时停止汇总。按同一命令重启即可跳过已完成图片。更换卡数前先停止旧任务。每个输出目录只启动一个调度脚本。

<details>
<summary>用作业调度系统分开运行准备、推理和汇总</summary>

所有节点使用相同的仓库版本、配置、模型路径与共享输出目录。先运行 prepare。分片编号从零开始，分片数量不能超过诗篇数。以下两条推理命令也可以分别交给两个单卡作业。

```bash
cfg=configs/print_full.yaml
ocr-mech print-study --config "$cfg" --mode prepare
CUDA_VISIBLE_DEVICES=0 ocr-mech print-study --config "$cfg" --mode run --num-shards 2 --shard-index 0
CUDA_VISIBLE_DEVICES=1 ocr-mech print-study --config "$cfg" --mode run --num-shards 2 --shard-index 1
ocr-mech print-study --config "$cfg" --mode report
```

</details>

### 如何构造样本

[开发集](../configs/datasets/poems_replay.yaml)包含已发现恢复的《春晓》。[留出集](../configs/datasets/poems_validation.yaml)使用另外 48 首，五言和七言各 24 首。使用 YAML 中的文本版本。诗名仅作记录。模型只收到图片和 `OCR:` 提示。

1. 每首指定一对相邻汉字，取其最后一次出现的位置。用种子 20261223 和原文初始化随机数生成器，从剩余合法位置无放回抽样。一次只互换一对相邻且不同的汉字，禁止跨标点。不同图片的位置允许相邻。
2. 每首每个字号共用一张原文对照图。每个位置各生成一张原语境换位图。另将该位置外的汉字重排，保留标点和目标位置，生成一对打乱语境的无换位图与换位图。正式配置每首每个字号生成 1 + 5 + 10 张。
3. 所有字号共用位置和打乱结果。行顶以原文为准。打乱语境后从对应的原语境图片复制目标双字格，保证目标区域像素一致。临近字形可能在字格边缘留下少量笔画，建议抽检 `images/` 与 `manifest.jsonl` 中的 `bbox`。

### 如何阅读结果

打开 `runs/print_full/summary.md`，再用 `restorations.csv` 逐项回看图片。完整转录、视觉网格、目标位置、参考图、原始输出和整图 CER 在 `transcriptions.parquet`。原始输出保留空白，评分去除空白。仅在最优编辑对齐能唯一定位相同长度的目标跨度时，判定保留、恢复或其他。其余标记为未对齐。

- `results.json` 按字号与语境汇总。SRR 分母为可对齐的换位图，下界分母为全部换位图。`matched_srr` 仅保留对应无换位图整句正确且换位可对齐的样本。检查分母，尤其是打乱语境后的对照识别率。
- `paired_size_difference` 比较原语境 12 px 与 24 px 的恢复率下界，方向为小字号减大字号。`paired_original_minus_shuffled` 在每个字号比较原语境减打乱语境。先按同一首同一位置配对，未对齐按未观察到恢复计，再对每首取均值。按诗重采样估计 95% 区间并做双侧符号翻转检验，跨字号的语境检验使用 BH 校正。正式配置重采样 5,000 次。
- 独立统计单位为诗篇，正式实验有 48 个聚类。各诗、各词的熟悉度没有独立标定。打乱语境同时改变局部可读性与全句连贯性。观察到的差异不能单独归因于记忆或某个注意力头。

`design.json` 保存合并配置、字体与数据哈希。`workers/` 记录运行环境、权重版本和耗时。`predictions/` 每图原子写入。汇总拒绝缺失、多余、数据指纹不符或混用权重的记录。已有设计会复用原图。修改字体、数据、模型、实现或解码设置时，换一个新的 `output_root`。完成后将关键信息填入[实验记录模板](records/TEMPLATE.md)。

## B　机制实验 1–4

建议先检查 [smoke](../configs/smoke.yaml)，再跑 [pilot](../configs/pilot.yaml)，最后运行 [full](../configs/full.yaml)。每个阶段使用单 GPU。机制实验单独使用 `data/<运行名>/` 和 `runs/<运行名>/`。

```bash
export CUDA_VISIBLE_DEVICES=0
bash scripts/run_server.sh configs/full.yaml
# 核对 summary.md、behavior/transcriptions.parquet、exclusions.json 和目标框叠加图
bash scripts/run_server.sh configs/full.yaml --continue
```

正式基线生成 1,200 个四图组和 1,200 个自然句对，共 7,200 张。四图组覆盖 20 个模板族 × 20 种编号条件（含无编号）× 3 档清晰度。自然句对始终清晰。达到对齐要求后最多选 400 个四图组进入机制分析。中断后重复相同命令，基线按图恢复解码，后续按[实验协议](EXPERIMENT_PROTOCOL.md)恢复。先用 pilot 实测资源消耗，机制干预次数随层数、头数和随机对照数增加。

## C　HNCD 全量对比解码评测与 HNSD LoRA 自蒸馏训练

免训练对比解码（HNCD v1/v2 及对照基线）和训练端自蒸馏（HNSD）均通过 YAML 配置管理，支持断点续跑、离线权重路径注入（`${ENV:-default}`）与多卡自动分片。算法细节与消融结果见 [初版记录](records/2026-12-25-hncd.md) 与 [基线消融与 BPE 子词约束改进记录](records/2026-12-25-hncd-v2-ablation.md)。

### 1. 对比解码评测（单卡 / 多卡）

| 配置文件 | 数据规模 | 包含的解码方法与输出产物 |
|---|---|---|
| [`configs/hncd_dev_ablation.yaml`](../configs/hncd_dev_ablation.yaml) | 391 块开发集（`mini_paddle_dev.jsonl`） | 单/双分支贪心基线、多字符长度惩罚、二维高斯、一维垂直滤波、均值替换及 HNCD v1/v2 消融 |
| [`configs/hncd_mini.yaml`](../configs/hncd_mini.yaml) | 375 块独立留出测试集（`mini_paddle_lock.jsonl`） | `runs/hncd_mini_lockbox/<model>/{baseline,hncd}.score.json` + `summary.md` |
| [`configs/hncd_full.yaml`](../configs/hncd_full.yaml) | 2,517 块全量留出测试集（排除全部开发集文档组，含 450 页 CHAOS + VisCGEC + 300 对 OmniDoc/Real5） | 同步运行基线、同输入双分支、词长惩罚、一维垂直滤波、二维高斯及 HNCD v1/v2，输出 `.score.json` + `summary.md` |

```bash
export OCR_MODEL_PADDLE16=/path/to/paddleocr-vl-16
export OCR_MODEL_PADDLE18=/path/to/paddleocr-vl-18
export OCR_MODEL_OVISOCR3=/path/to/OvisOCR3

# 干跑核对路径、模型与解码方法列表（不加载权重）
python scripts/run_hncd_config.py --config configs/hncd_full.yaml --dry-run

# 构建全量无泄漏评测清单与独立训练集（自动校验 group_id 和图像路径零交集并记录 SHA-256）
python scripts/build_full_benchmark.py --config configs/hncd_full.yaml

# 单卡或四卡全量评测（中断后重复同一命令即可按 sample_id 自动续跑）
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/run_hncd_server.sh configs/hncd_full.yaml

# 只跑指定模型或指定方法子集
CUDA_VISIBLE_DEVICES=0,1 bash scripts/run_hncd_server.sh configs/hncd_full.yaml --models paddleocr_vl18,ovisocr3
```

所有 `.score.json` 自动汇总扰动词忠实召回率/改写率、清晰文档 CER、退化文档（实拍/手写/重模糊）CER、推理延迟比，以及基于精确 Zhang-Shasha 树编辑距离的表格 **TEDS / 纯结构 TEDS-S**（`Q_table_teds`）。

### 2. 训练端：HNSD LoRA 自蒸馏与严格控制变量基线

需在服务器环境安装 `peft`（`pip install peft`）。脚本通过 `model.disable_adapter()` 复用同一份冻结底座权重计算参考分布 $\pi_{\text{ref}}(\cdot \mid V)$ 与 $\pi_{\text{ref}}(\cdot \mid \mathcal{S}(V))$，无需加载第二份基础模型。所有训练模式默认使用完全一致的模糊/JPEG 退化增广比例与更新步数，默认读取与全部评测集无交集的 `full_train_pool.jsonl`。

```bash
# 核对各训练模式的样本数与配置参数（无需 GPU）
python scripts/train_hnsd.py --config configs/hnsd_train.yaml --mode hnsd_full --dry-run

# 运行控制变量对照实验：
# 1) 全训练集对照（同样本、同退化增广）
python scripts/train_hnsd.py --config configs/hnsd_train.yaml --mode plain_sft
python scripts/train_hnsd.py --config configs/hnsd_train.yaml --mode sft_ref_kl
python scripts/train_hnsd.py --config configs/hnsd_train.yaml --mode vcsd_2d
python scripts/train_hnsd.py --config configs/hnsd_train.yaml --mode hnsd_full

# 2) 无错字标注子集对照（含行内视觉特征随机列交换增广）
python scripts/train_hnsd.py --config configs/hnsd_train.yaml --mode plain_sft_notypo
python scripts/train_hnsd.py --config configs/hnsd_train.yaml --mode hnsd_zero_typo
```

训练完成后 LoRA 权重保存在 `runs/hnsd_train/<mode>/final_adapter`，合并后即可使用单分支贪心解码（`1.00×` 单流推理）在留出测试集上评估。

## 验证边界

本地完成了 48 张印刷体图片的真实单卡复测和四项机制实验的 smoke 验收。两条线的 pilot、full 均检查了全量渲染。分片与恢复通过模拟模型测试。多卡硬件吞吐、正式推理和大规模干预结果待服务器验证。

<div align="center">

# Seeing versus Knowing

**生成式 OCR 在视觉证据与语言先验冲突时，会照着读，还是顺手改写？**

[实验协议](docs/EXPERIMENT_PROTOCOL.md) · [模型适配](docs/MODEL_ADAPTER.md) · [中文错序案例](docs/READING_ORDER.md) · [实测记录](docs/records/2026-12-23.md) · [研究计划](OCR_Mechanistic_Interpretability_Codex_Plan_20261223.md)

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-frozen%20weights-EE4C2C)
![Transformers](https://img.shields.io/badge/Transformers-5.14.1-F2C744)
![OCR](https://img.shields.io/badge/PaddleOCR--VL-1.6-147D80)

</div>

| 正常语序 | 相邻换位 7 处 |
|:---:|:---:|
| ![正常语序](data/examples/chalkboard_normal.png) | ![指定错序](data/examples/chalkboard_reference.png) |

右图开头是「研表究明」。模型若输出「研究表明」，意思通顺，却改动了原文。本项目固定 OCR 模型权重，分别测量**自然转录、逐层偏好、组件因果效应和通路效应**。所有实验由 YAML 配置，输出逐样本 Parquet、统计表、可视化和运行记录。

**本地 smoke**　PaddleOCR-VL-1.6 在 RTX 5070 Ti 上完成基线与四个实验。72 张短文本图全部转录正确。上图两种长文本也都读对，另 6 个随机版本中有 2 个各漏一字。此次没有观察到明确的语序恢复。小样本仅用于检查实现。[查看实测数据和限制](docs/records/2026-12-23.md)

**外部手写样例**　PaddleOCR-VL-1.6 将 VisCGEC 的「一周右左」读成「一周左右」。同句排印成单行或多行时均保留原序。[查看 104 条外部样本的筛选和复测结果](docs/records/2026-12-24.md)

## 实验一览

| 阶段 | 回答的问题 | 主要产物 |
|---|---|---|
| [behavior](src/ocr_mech/experiments/behavior.py) | 真的改写了吗，还是漏读、重复或错序？ | 转录、CER、SRR、候选 margin、对齐图 |
| [exp1](src/ocr_mech/experiments/exp1_probe.py) | 哪些层能读出字符身份，何时偏好翻转？ | Logit Lens、线性探针、逐层曲线 |
| [exp2](src/ocr_mech/experiments/exp2_patch.py) | 换入反事实激活会改变预测吗？ | 双向效应、空间和随机对照、层候选 |
| [exp3](src/ocr_mech/experiments/exp3_heads.py) | 哪些头传递视觉或上下文信息？ | 头集合、消融、固定注意力的 Value 替换 |
| [exp4](src/ocr_mech/experiments/exp4_paths.py) | 头的影响有多少经同层 MLP 传递？ | 中介、阻断、单边干预、留出集验证 |

## 快速开始

若通过离线 Git 包迁移到服务器，先将 `OCRVLM.bundle` 复制到服务器，然后执行以下命令。已有工作树可直接进入项目根目录。

```bash
git clone -b main OCRVLM.bundle OCRVLM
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

**规模说明**　内置中文数据有 20 个模板族。pilot 和 full 使用编号和局部模糊构造重复条件。独立模板数决定统计解释范围。服务器正式研究建议先补充并审核[模板](configs/datasets/text_counterfactual.yaml)。本地仅执行了 toy 和 smoke，未运行 pilot 或 full。

运行配置继承自 [smoke.yaml](configs/smoke.yaml)，模型和数据集路径相对于 YAML 所在目录。修改配置后使用新的 `output_root` 末级名称。该名称同时标识数据目录。中断时以相同配置重跑脚本，成功阶段自动跳过。[恢复粒度与统计定义](docs/EXPERIMENT_PROTOCOL.md)

## 项目结构

```text
configs/                模型、数据集、案例和运行规模
src/ocr_mech/
  adapters/             Toy 和 PaddleOCR-VL 接入
  data/                 模板、渲染、规则换位和对齐
  tracing/              动态位置和 hook 生命周期
  interventions/        组件、head、Value 和通路干预
  experiments/          基线、案例和实验 1–4
  metrics/              行为指标、因果对比和组级统计
  report/               图表与运行摘要
tests/                  单元测试与端到端测试
docs/                   协议、适配说明和版本化验收记录
scripts/                本地检查与服务器入口
```

复现时保留 `run_manifest.json`、`model_info.json`、`results.json` 和数据清单。模型、全量数据、运行目录、检查点和日志由 Git 忽略。提交实验变更时附上模型版本、配置、种子、验证命令与限制，可直接使用[记录模板](docs/records/TEMPLATE.md)。

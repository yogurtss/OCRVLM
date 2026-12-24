<div align="center">

# Seeing versus Knowing

**生成式 OCR 在视觉证据与语言先验冲突时，会照着读，还是顺手改写？**

[四架构机制总表](docs/records/2026-12-24-cross-architecture.md) · [无训练改进与副作用压测](docs/records/2026-12-24-mitigation.md) · [跨任务机制](docs/records/2026-12-24-cross-task.md) · [长段落与跨字形实验](docs/DOCUMENT_EXPERIMENTS.md) · [表格结构研究笔记](docs/TABLE_STRUCTURE_RESEARCH.md) · [服务器指南](docs/SERVER_RUNS.md) · [实验协议](docs/EXPERIMENT_PROTOCOL.md) · [模型适配](docs/MODEL_ADAPTER.md) · [研究计划](OCR_Mechanistic_Interpretability_Codex_Plan_20261223.md)

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-frozen%20weights-EE4C2C)
![Transformers](https://img.shields.io/badge/Transformers-5.14.1-F2C744)
![OCR](https://img.shields.io/badge/PaddleOCR--VL-1.6-147D80)

</div>

| 正常语序 | 相邻换位 7 处 |
|:---:|:---:|
| ![正常语序](data/examples/chalkboard_normal.png) | ![指定错序](data/examples/chalkboard_reference.png) |

右图开头是「研表究明」。模型若输出「研究表明」，意思通顺，却改动了原文。本项目固定 OCR 模型权重，分别测量**自然转录、逐层偏好、组件因果效应和通路效应**。所有实验由 YAML 配置，输出逐样本 Parquet、统计表、可视化和运行记录。

**印刷体复现**　PaddleOCR-VL-1.6 在 24 张换位图中恢复了 1 处原序，24 张正常图全部正确。第二次运行逐图得到相同输出。单例可确认现象存在，无法据此推断字号效应。[查看原图与逐图记录](docs/records/2026-12-24-print.md)

| 《春晓》换位图 | 图中末句 | 模型输出 |
|---|---|---|
| ![12 px](data/examples/chunxiao/02_12_swap.png) | 花落知少多 | 花落知**多少** |
| ![24 px](data/examples/chunxiao/02_24_swap.png) | 花落知少多 | 花落知**少多** |

**机制实验 smoke**　PaddleOCR-VL-1.6 在 RTX 5070 Ti 上完成基线与四个实验。72 张短文本图全部转录正确。上图两种黑板长文本也都读对，另 6 个随机版本中有 2 个各漏一字。[查看实测数据和限制](docs/records/2026-12-23.md)

**外部手写样例**　PaddleOCR-VL-1.6 将 VisCGEC 的「一周右左」读成「一周左右」。同句排印成单行或多行时均保留原序。[查看 104 条外部样本的筛选和复测结果](docs/records/2026-12-24.md)

**跨任务（文本 / 表格 / 公式）与四架构机制复现**　在 60 个独立家族（220 张清晰图）上，PaddleOCR-VL-1.6、PaddleOCR-VL-1.8、OvisOCR3 与 OXR-1.0 均在 70%–85% 深度发现稀疏的“视觉前瞻整词合并头”（占解码器头 1.7%–4%，四模型合计 95/96 样本严格比视觉读出头多往后看 +0.64~+1.46 列），叠加末层解码前缀头覆盖早期忠实视觉读出；公式清晰图改写率为 0%。[查看四架构全景对照](docs/records/2026-12-24-cross-architecture.md)

**无训练机制改进与模糊副作用边界**　仅用 PaddleOCR-VL-1.6 发现集选出的 Top-10 头进行冲突门控解码（`gated_top10_zero`），无需训练即可将留出集清晰篡改改写率在 1.6 上从 53.8% 降至 15.4%，零样本迁移到 1.8 上更降至 **0.0%（0/13）**，同时在真实手写 VisCGEC 救回「一周右左」；在正常清晰、轻度模糊（1.2）与中度模糊（1.8）上几乎零损伤，仅在重度全图失焦（2.4）的中文上显现“抗模糊去噪电路”的根本权衡。[查看完整压测报告](docs/records/2026-12-24-mitigation.md)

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
| [mitigation](src/ocr_mech/experiments/mitigation.py) | 关掉合并头能否零训练救回改写，副作用边界在哪？ | 常驻压制 vs 冲突门控、3 档全图模糊压测、手写验证 |

## 快速开始

使用有仓库权限的账号克隆。离线迁移时可将下面的仓库地址替换成本地 `OCRVLM.bundle`。

```bash
git clone -b main https://github.com/yogurtss/OCRVLM.git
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
  interventions/        组件、head、Value 和通路干预
  experiments/          基线、案例和实验 1–4
  metrics/              行为指标、因果对比和组级统计
  report/               图表与运行摘要
tests/                  单元测试与端到端测试
docs/                   协议、适配说明和版本化验收记录
scripts/                本地检查与服务器入口
```

复现时保留 `run_manifest.json`、`model_info.json`、`results.json` 和数据清单。模型、全量数据、运行目录、检查点和日志由 Git 忽略。提交实验变更时附上模型版本、配置、种子、验证命令与限制，可直接使用[记录模板](docs/records/TEMPLATE.md)。

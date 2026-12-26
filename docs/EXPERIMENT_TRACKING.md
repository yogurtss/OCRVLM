# 用 YAML 配置数据、放大评测和追溯结果

适用于 [批量评测](../scripts/run_matrix.py) 和 [HNSD 训练](../scripts/train_hnsd.py)。安装、模型路径、数据迁移和全部方法见 [dev 服务器指南](DEV_MATRIX.md)。从仓库根目录运行下列命令。

## 从 10% 跑到全量

[主配置](../configs/server.yaml) 管理模型、解码参数、数据集和批处理默认值。[数据配置示例](../configs/datasets/server_example.yaml) 可单独复制到服务器，替换挂载路径和采样设置。两份文件都有中文注释。只移动内置数据时，设置 `OCR_BENCH_ROOT` 即可。解包历史数据时保留 `data/` 和 `runs/` 的相对位置，清单会引用两处图片。

```bash
export OCR_BENCH_ROOT=/mnt/ocr/data/benchmarks
# 预览模型、兼容方法、选中组数和预测总数，不写实验记录
python scripts/run_matrix.py --suites full --ratio 0.1 --dry-run

# 同一批次跑 10%、50%、100%，生成一张汇总表
python scripts/run_matrix.py --config configs/server.yaml \
  --dataset-config configs/datasets/server_example.yaml \
  --models paddle16,paddle18,ovis --preset core --suites full10,full50,full \
  --seed 20261224 --tag full-scale --output-root runs/scale
```

三个规模使用同一份 full 清单，样本有重叠，分别报告指标。不要同时传 `--ratio`，它会覆盖全部套件的比例。要运行所有兼容配置，把 `core` 改为 `all`。脚本默认使用调度器分配的 `CUDA_VISIBLE_DEVICES`，也可以传 `--gpus 0,1`。并发提交不同作业时分别指定 `--output-root`，避免同时写缓存和最新汇总。

也可以只编辑主 YAML，之后直接运行 `python scripts/run_matrix.py --config configs/server.yaml`。例如将已有的 `execution` 替换为下列设置，同时把顶层 `ratio` 改为 `0.1`。

```yaml
execution:
  suites: [full]                     # 可填多个套件，分别统计
  models: [paddle16, paddle18, ovis] # 可换成 models 下的其他名称
  preset: core                       # 若只选个别方法，改用 methods 列表
  gpus: "0,1"                        # 显式 --gpus 优先，其次是 CUDA_VISIBLE_DEVICES
  limit_per_task: 0                  # 正式实验保留整组，禁用逐任务截断
  tag: full-pilot                    # 用于检索记录
```

## 自有清单和来源比例

```bash
# 使用示例中的 pilot 套件，只建清单并记录抽样情况，无需 GPU 推理
python scripts/run_matrix.py --dataset-config configs/datasets/server_example.yaml \
  --suites pilot --prepare-only

# 使用示例中的 custom 套件。挂载目录内应有 images/ 和 splits/。
export OCR_CUSTOM_ROOT=/mnt/my_ocr
python scripts/run_matrix.py --dataset-config configs/datasets/server_example.yaml \
  --suites custom --dry-run
```

| 配置项 | 解析和优先级 |
|---|---|
| `--dataset-config` | 可写 `bench_root`、`ratio`、`seed`、`suites`。同名套件**整项替换**，需要的 `exclude` 一并写入，其余套件保留。 |
| `bench_root` 与套件 `root` | 前者相对仓库，后者相对前者。可以直接用绝对路径。命令行 `--bench-root` 优先。 |
| `manifest`、`exclude`、`image_root` | 均相对套件根目录。清单每行的 `image` 相对 `image_root`，省略时相对套件根目录。均支持绝对路径。单套件可用 `--manifest`、`--image-root` 临时覆盖。 |
| `seed` 与 `ratio` | 命令行优先，其次是套件值、顶层值。顶层种子还控制推理，套件种子仅控制该套件抽样。 |
| `source_ratios` | 套件内按 `source` 名称预筛，取值 0 到 1。0 表示排除，未配置的来源默认全部保留。未知来源会报错。 |

清单为 JSONL，最小文字示例为

```json
{"sample_id":"doc1-a","group_id":"doc1","source":"scan","task":"text","quadrant":"Q2_normal_clear","image":"doc1/a.jpg","gt":"合同编号"}
```

其他任务及异常片段字段见[清单格式](DEV_MATRIX.md#数据迁移规模和划分)。每张图片的样本 ID 唯一。同一原文的清晰、实拍、退化和反事实图共用一个 `group_id`。抽样前校验完整清单与排除清单中的组和图片路径，避免小比例掩盖数据泄漏。

先按组匹配的来源配置分桶，在各桶按保留率筛选。多来源配对组共享同一个保留率，同组命中不同保留率时停止。随后按全局或套件 `ratio` 从剩余组抽样，要求 `0 < ratio <= 1`。两步均向上取整，无放回，最后保持原始行序。保留率不会强制各来源在最终样本中占指定份额。固定清单、来源规则和种子后，增大 `ratio` 会包含较小比例的全部组。内置 full 清单在种子 20261224、无来源预筛、10% 时选中 935 组中的 94 组，共 252 条。最后再用 `--limit-per-task` 会拆组，仅用于冒烟检查。

## 查看进度和续跑

`scripts/run_matrix.py` 默认显示 OmniDocBench 1.6 裁剪页数、各 GPU 的推理进度以及评分进度。推理按套件、模型、方法和分片分别计数，混合来源时附当前来源。启用 `runtime.resume` 时，复用同一命令从已写入的样本数继续。已有完整预测的分片显示 `cached`，跳过模型推理。评分先计算基础指标，再按数据集统计 Edit 等指标。

进度条写到标准错误。非交互式作业在开始、结束和运行中约每 30 秒输出一行，刷新时机取决于下一条样本何时完成。用 `2>&1` 同时保存普通输出和进度。矩阵和历史报告都支持 `--no-progress` 或环境变量 `OCR_PROGRESS=0`。显示选项不影响缓存和抽样。

```bash
python scripts/run_matrix.py --suites omnidoc16_10 --models paddle16 --methods baseline > matrix.log 2>&1
python scripts/report_matrix.py --output-root runs/server --all --no-progress
```

## 从一行指标找到原配置

每次准备、评测或合并都会创建实验编号。以下路径相对 `output_root`。默认批评测目录为 `runs/server`。

| 文件 | 用途 |
|---|---|
| `experiments.jsonl` | 每次结束追加一行，含实验编号、标签、状态、阶段、时间、Git 提交、配置摘要和相对记录路径。 |
| `experiments/<id>/input_*.yaml` | 原样保留主配置及相关数据、构建或训练 YAML，包括注释。 |
| `experiments/<id>/resolved.yaml` | 展开环境变量和命令行覆盖项后的配置。评测包含最终模型与方法矩阵。阶段、标签与启动命令见同目录记录。 |
| `experiments/<id>/experiment.json` | 命令、工作区状态、依赖版本、路径、源清单与所选清单 SHA-256、实际组数及按任务和来源的条数。失败或键盘中断会记录原因。 |
| `experiments/<id>/report.md` | 适合直接查看的运行报告，含汇总指标或训练最后一步指标。 |
| `experiments/<id>/summary.csv`、`summary.md` | 每次评分归档的[分数据集结果](DEV_MATRIX.md#分数据集查看结果)。输出根目录的同名文件仅反映最近一次评分。 |
| `experiments/<id>/datasets/` | 按套件和数据集拆开的 Markdown 与 CSV。 |
| `experiments/<id>/by_task.csv`、`suite_summary.csv` | 原始来源与任务明细、兼容旧格式的套件总表。 |
| `reports/<id>/` | [从已有预测补表](DEV_MATRIX.md#只用已有预测补表)时的独立输出目录，保留原实验编号。 |
| `<套件与抽样子目录>/manifest.jsonl` | 实际使用的样本。位置见 `experiment.json` 的 `datasets.<套件>.output`。模型目录含缓存校验用的 `run.json`、逐样本预测和 `.score.json`。 |

在 CSV 中找 `experiment_id` 和 `config_sha256`，对应本次评分的归档目录和 YAML 文件摘要。`config_path` 是当时的绝对路径。移动结果目录后按编号查找。`sample_ratio` 为请求的抽样比例，`sample_groups` 和 `n` 是实际组数和条数，原有 `ratio` 是相对基线的耗时倍数。

复用缓存时，`prediction_runs` 列出实际生成预测的实验编号。逐图 JSONL 也带原始编号和配置摘要，旧缓存标记为 `legacy`。仅重评分不会把旧预测归到新实验名下。

```bash
# 从最新汇总的第一行结果取实验编号，再核对文件摘要
root=runs/scale
id=$(awk -F, 'NR==2 {print $1}' "$root/summary.csv")
cfg="$root/experiments/$id/resolved.yaml"
sha256sum "$cfg"
# 保持原始数据、模型路径和 GPU 分片数，只重算指标
python scripts/run_matrix.py --config "$cfg" --merge-only
# 再次推理并隔离旧缓存。改动输出路径后，生效 YAML 的摘要也会改变。
python scripts/run_matrix.py --config "$cfg" --output-root runs/repeat
```

直接重跑原命令可续跑。数据和权重需另外保存，清单摘要不覆盖图片字节。更换代码、图片、模型版本或分片数时请换输出目录。强制终止进程可能使记录停在 `running`，未写入完成索引。配置、命令和解析后的路径会落盘，请勿将密钥放进配置或命令行。

## 训练与评测关联

[训练 YAML](../configs/hnsd_train.yaml) 中的 `data.bench_root` 控制清单和图片根目录。`data.train_manifest` 和 `--train-manifest` 可用相对或绝对路径。显式传入后禁用备用清单。先按训练模式过滤，再按 `data.source_ratios`、`data.ratio` 和 `training.seed` 抽组，训练时跳过超长序列。记录区分抽中条数、跨轮累计有效样本数和实际优化步数。最后一批不足梯度累积步数时，按实际样本数归一化并更新一次。

```bash
python scripts/train_hnsd.py --config configs/hnsd_train.yaml --mode hnsd_full \
  --ratio 0.1 --output-root runs/lora10/paddle16 --tag train10
python scripts/run_matrix.py --models paddle16 --suites full --methods baseline \
  --lora-root runs/lora10 --output-root runs/eval10
```

每个训练模式在 `<output_root>/<mode>/` 保存索引、实验目录、`training.jsonl`、`resolved_config.yaml` 和 `final_adapter/experiment.json`。已有最终适配器时需更换输出目录。使用新适配器评测时，`training_runs` 指向训练编号和配置摘要，评测目录同时归档训练 YAML。基础模型保持冻结。

# dev 分支的 OCR 方法与服务器批量测试

[统一入口](../scripts/run_matrix.py) · [配置与参数](../configs/server.yaml) · [原始实验记录](README.md) · [分阶段机制实验](SERVER_RUNS.md) · [YAML 配置、抽样与实验追溯](EXPERIMENT_TRACKING.md)

## 冻结模型的快速迭代

本地优先用 Paddle 1.8 的 `vis_dev` 或 `public_dev`。指定 `--dataset-config configs/datasets/public_eval.yaml` 和所需的 `--methods`，沿用同一原读，单独评估改对、改坏与成本。服务器预留 `server_vis` 和 `server_fresh`。见[方法实测](records/2026-12-26-frozen-ocr.md)和[数据准备与命令](FROZEN_OCR_PROTOCOL.md)。这些可选方法不改变下方历史预设的范围。

| 用途 | 显式指定的方法 | 对照与限制 |
|---|---|---|
| 单行纠错 | `cover_lines,span_fusion,boundary_sum` | 均需额外的冻结 PP-OCRv6。依次比较首个共同右邻处的路径和、原生完整分、单处修改。`score_lines.py` 可重算单条路径、首步、整行、组合最高分等对照。 |
| 混排文档回归 | `cover_lines,span_lines,span_fusion,paddle_regions` | 分开评估单行检查、题注、格线和编号。保留原读全对变错的计数。 |
| 无额外权重 | `view_fusion,right_context,focus` | 测同模型重读及图像干预。逐条计入额外前向，避免当作等成本。 |
| 混排二次读图 | `cover_lines,document_fusion,view_fusion` | 较慢。先检查第二视图能多改对哪些内容，单列外框误判。 |
| 跨架构 | `--models ovis --methods cover_lines,span_fusion` | 只用纯文字套件及 Ovis 自带的提示。混合套件会报错。表格与公式分支限定 Paddle。 |

## 复现既有批跑

先用 `core` 比较一维视觉对比、表格双轴对比、晚层历史重放、保护版和 BVCE-C3E。Omni 系列先看正文 Text Edit、公式 Formula Edit、表格 TEDS 和 TEDS-S。异常文本看忠实召回，同时对照正常文本 CER 和截断数。用 `dev` 选参数，锁定后再跑 `full`。合成 `smoke` 只检查流程。

| 优先级 | 方法 | 现有证据及放大时要验证的问题 |
|---|---|---|
| 首轮 | BVCE-C3E | [BVCE 记录](records/2026-12-26-bvce-c3e-unified.md)显示在两款 Paddle 模型上存在不同的收益与回退。建议分别看实拍和清晰表格的 TEDS-S，以及验证后实际采纳的修正数。 |
| 首轮 | DS-DCD+、DS-DCD | [历史记录](records/2026-12-25-ds-dcd-unified.md)中 Paddle 1.8 的嵌套公式命中从 95/128 升至 120/128。需验证实拍表格、退化文字和 OXR 的迁移效果。 |
| 首轮 | HNCD v1、v2 | [开发集消融](records/2026-12-25-hncd-v2-ablation.md)支持水平邻域与 BPE 约束。要同时统计忠实召回增益和正常图误改。 |
| 首轮 | OACD-Mean、Max | [结构记录](records/2026-12-25-oacd-table-structure.md)显示受控跨格与实拍表现有差异。用 `structure` 对照两个方向、环形滤波及融合方式。 |
| 机制验证 | DSHA、MV-HLC、选头抑制与冲突门控 | 分别检查历史、视觉和具体头的作用。[早期选头](records/2026-12-24-mitigation.md)在重模糊正常图上有副作用。 |
| 探索 | CEC、平衡历史重排、表宽延迟决定与重放 | 候选由预测生成，覆盖范围有限。关注有多少样本实际改变、改变后整表是否改善。 |
| 另跑训练 | HNSD、SFT 与 KL 对照 | [训练方案](records/2026-12-25-hncd.md)检验单次推理能否保留解码收益。只更新独立 LoRA 参数。 |

## 服务器准备

```bash
git clone -b dev https://github.com/yogurtss/OCRVLM.git
cd OCRVLM
python3.11 -m venv .venv
source .venv/bin/activate
# 先安装与服务器 CUDA 驱动匹配的 torch 和 torchvision
python -m pip install -e '.[dev,paddle]'
python -m pytest -q

export OCR_FONT=/path/to/NotoSansCJK-Regular.ttc
export OCR_MODEL_PADDLE16=/models/paddleocr-vl-16
export OCR_MODEL_PADDLE18=/models/paddleocr-vl-18
export OCR_MODEL_OVISOCR3=/models/OvisOCR3
export HF_HUB_OFFLINE=1
# 可选，OXR 会执行该目录中的 configuration_oxr.py 和 modeling_oxr.py，只使用可信本地快照
export OCR_MODEL_OXR1=/models/OXR-1.0
```

从仓库根目录运行。前三个模型也支持在线模型 ID，在线使用时取消对应路径和 `HF_HUB_OFFLINE`。正式实验推荐固定本地快照或在模型项填写 `revision`。Ovis 本地目录的 `prompts/` 应一并复制，缺少时使用内置提示词。单卡要能容纳一整个模型及多路解码缓存。

```bash
# 单卡，三种任务各一张，无需真实语料
python scripts/run_matrix.py --models paddle16 --suites smoke --limit-per-task 1

# 四模型计划，检查已存在清单、图片、重复 ID 和排除组。缺清单时只打印缺项
python scripts/run_matrix.py --models paddle16,paddle18,ovis,oxr --suites full --preset all --dry-run

# 四卡首轮，先跑已经准备好的 full
CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/run_matrix.py \
  --models paddle16,paddle18,ovis,oxr --suites full --preset core

# 相同参数和卡数下可复用首轮结果，补跑全部兼容方法
CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/run_matrix.py \
  --models paddle16,paddle18,ovis,oxr --suites full --preset all

# 也可只跑指定方法或多套清单，基线和依赖自动加入
python scripts/run_matrix.py --gpus 0,1 --models paddle16,paddle18 \
  --suites dev,context,cf --methods hncd_v2_full,oacd_mean,ds_dcd_plus --output-root runs/check
```

每张 GPU 启动一个进程，按清单序号取模分片，同一进程在不同方法和数据集间复用模型。默认读 `CUDA_VISIBLE_DEVICES`，未指定时用卡 0。调度器已分配 GPU 时沿用其环境变量。默认三模型不含 OXR。`--limit-per-task N` 依次取每个任务前 N 条，输出到单独子目录，可能破坏配对，不用于正式比较。

| 模型 | `core` 配置数 | `all` 配置数 | 约束 |
|---|---:|---:|---|
| `paddle16`、`paddle18` | 各 7 | 各 39 | 含 Paddle 专用 BVCE、选头、CEC、重放和各自的对照 |
| `ovis` | 4 | 18 | 混合注意力不支持 DSHA 和推测步 KV 回滚。保留 MV-HLC、空间对比及可执行的 BPE 约束，跳过单步前瞻校验。 |
| `oxr` | 6 | 23 | 经本地 OXR 视觉合并和 Qwen3 解码器运行，使用 Markdown 提示。跨架构结果仍需全量验证。 |

四模型全量首轮共 60,408 条预测，全部方法共 299,523 条，含基线和对照。多种方法在非目标任务上可能与基线或 HNCD 相同。单独指定一个完全不支持的方法会报错，跨模型组合以打印的逐模型计划为准。

## 方法与分支对应关系

三个分支依次继承。`dev` 从 `experiments/counterfactual-context` 的 `1eef955` 建立，保留 `experiments/document-mechanisms` 的 `9723590` 和 `main` 的 `aa1c7c5`。工作区中的 OACD、DS-DCD 与公式评分另存为 `18fdfe8`。以下列出可生成转录的全部预设，精确参数见 YAML。`all` 取全部配置，`core` 取 `baseline,hncd_v1,hncd_v2_full,oacd_mean,ds_dcd,ds_dcd_plus,bvce_c3e` 的兼容子集。

| 来源 / `--preset` | 配置名（共有 `baseline` 省略） | 检验内容 |
|---|---|---|
| document-mechanisms / `spatial` | `identical_b2`、`len_pen_10`、`len_pen_20`、`vcd_mean_erased`、`vcd_vertical`、`vcd_2d_gaussian`、`vcd_2d_ring`、`hncd_v1`、`hncd_v2_bpe`、`hncd_v2_full` | 同图双分支、词长惩罚、空间滤波及 BPE 约束。旧名 `hncd` 对应 v1，`hncd_v2_lex` 对应 v2 full。 |
| document-mechanisms / `heads` | `head_baseline`、`const_L13_4_half`、`const_L13_4_zero`、`const_top10_zero`、`gated_top10_zero` | 复用 1.6 发现集选头，迁移至 1.8。选头常驻抑制使用原生 generate，比较时同时看原生 `head_baseline`。 |
| counterfactual-context / `cec` | `hncd_v2_full`、`raw`、`global`、`cec`、`expanded_raw`、`expanded_cec` | 用合成开发族 0–3 估计偏置，比较无偏置、全局和按历史校准。扩展版比较两条 OCR 候选、扫描多处表格候选。 |
| counterfactual-context / `replay` | `balanced`、`width_deferred`、`width_replay` | 平衡表格或公式历史，推迟决定标题跨度或重放修正前缀。无候选时保留原输出。 |
| 工作区 / `structure` | `hncd_v2_full`、`struct_h`、`struct_v`、`struct_2d_ring`、`oacd_max`、`oacd_max_e002`、`oacd_mean` | 横向词法对比与结构分支。旧开发脚本的 `oacd_max_e01` 对应 `oacd_max`，`oacd_mean` 用锁定参数。 |
| 工作区 / `dual` | `hncd_v2_full`、`mv_hlc`、`dsha`、`dsha_L0_ctrl`、`dsha_recent_ctrl`、`ds_dcd`、`ds_dcd_plus` | 单独关闭历史或词法通道，比较全层和近端历史对照，验证跨格及公式版式保护。 |
| dev / `bvce` | `bvce_lam0`、`bvce`、`bvce_c3e` | 使用相同的表格候选生成，对比纯似然、全局贝叶斯验证和首个分歧处的决策与下游后果验证。 |

### BVCE-C3E 批量评测

```bash
# 仅比较基线和 C3E，按文档组取 full 的 10%
python scripts/run_matrix.py --models paddle16,paddle18 --suites full \
  --methods bvce_c3e --ratio 0.1 --tag bvce-pilot --output-root runs/bvce_trial

# 全部三种验证方式与基线，同一批次分别报告 10%、50%、100% 三种规模
python scripts/run_matrix.py --models paddle16,paddle18 --preset bvce \
  --dataset-config configs/datasets/server_example.yaml --suites full10,full50,full \
  --output-root runs/bvce_scale
```

`core` 包含锁定的 `bvce_c3e`，`all` 包含三个版本。表格分支使用 Paddle 的 OTSL 结构词表与历史重放，Ovis 和 OXR 跳过这三项。非表格任务均调用带保护的双通道解码器。文字和公式只需运行一次主方法即可检查该路径。

在 [server.yaml](../configs/server.yaml) 的 `methods.bvce_c3e` 下配置候选通道、先验系数和采纳阈值。两个全局对照继承共用参数，分别使用 `pmi_lambda=0` 和 `0.5`。只有 C3E 使用 `downstream_weight` 与 `accept_margin`。做消融时给改动后的参数另起方法名或换输出目录。

汇总表的 `bvce_verified` 为产生多个不同候选、进入验证的表格数，`bvce_accepted` 为最终选择非基线候选的表格数。没有表格验证分支的行留空。逐图 JSONL 保存 `selected`、`n_candidates`、分叉位置，存在分歧时还保存 `cand_scores`。C3E 分数是相对基线的增益，全局版分数是各候选的目标值。采纳修正是否改善结构需结合 TEDS-S 判断。配置可从[实验编号反查](EXPERIMENT_TRACKING.md)。

[历史专项脚本](../scripts/run_bvce_benchmark.py) 保留原六套评测、分来源指标与聚类自助法区间，使用独立缓存。历史 `hncd_v2_lex` 对应矩阵中的 `hncd_v2_full`。历史上下文迁移使用较短的生成预算，原全局版公式的词法开关也曾不同，不能将矩阵重跑直接视作历史结果。

### 机制实验与专用分析

这些实验测量中间激活或依赖指定反事实对。请用各自的协议，结果单独报告。

- **main** 的 Toy 与 Paddle 基线、Logit Lens、线性探针、反事实激活替换、注意力头和 Value 消融、MLP 中介与路径阻断，按[服务器指南](SERVER_RUNS.md)先核对 `behavior` 再依次跑 `exp1` 到 `exp4`。印刷体语序用 `bash scripts/run_print.sh configs/print_full.yaml`。
- **document-mechanisms** 的段落长度、密度、位置、手写、历史和视觉交叉重放见[文档协议](DOCUMENT_EXPERIMENTS.md)。跨任务 2×2 分解、头扫描和 L13 来源阻断使用 `ocr-mech cross-task --config configs/cross_task_full.yaml --mode behavior` 等分阶段命令，先用 `prepare` 生成样本。历史架构复核保留 `scripts/verify_*.py`。
- **counterfactual-context** 的历史与图像解耦、KV 交换、等长控制、自由生成重排使用 `python -m ocr_mech.experiments.context --model "$OCR_MODEL_PADDLE16" --output runs/context_v1/paddle16 --stage all`。`cec_budget`、`cec_width_pairs` 和 `cec_width_report` 为历史缓存诊断。`scripts/run_oacd_dev_*.py` 保留开发集扫参，`scripts/run_ds_dcd_eval.py` 保留专用聚类自助法评分。

## OmniDocBench 1.6

使用 [OmniDocBench 固定版本](https://huggingface.co/datasets/opendatalab/OmniDocBench/tree/aa1ee96d106dbe53d0ae59474d75c6e6d9b53fec) 的全部 1,651 页标注，按 [server.yaml](../configs/server.yaml) 中的文档组比例抽样。读取未标为忽略的正文、独立公式、表格，分别用 text、LaTeX、HTML 作为真值。1,602 页包含这些区域。按标注框每边外扩 4 像素后裁剪，使用现有 OCR 矩阵。主要看 `text_edit`、`formula_edit`、`teds` 和 `teds_s`，详见[指标定义](#指标定义)。该结果是区域识别指标，与官方整页解析总分口径不同。

```bash
# 指向含 OmniDocBench.json 和 images/ 的目录。默认在 $OCR_BENCH_ROOT/raw/OmniDocBench。
export OCR_OMNIDOC16_ROOT=/mnt/datasets/OmniDocBench
# 联网准备时按需补全原图，离线已备齐时省去 --download-omnidoc16
python scripts/run_matrix.py --suites omnidoc16 --prepare-only --download-omnidoc16
# 一个实验同时报告 10%、50% 和全量。只跑全量可将 --suites 改为 omnidoc16。
python scripts/run_matrix.py --models paddle16,paddle18 --preset core \
  --suites omnidoc16_10,omnidoc16_50,omnidoc16 --tag omni16
```

| 套件（默认种子 20261224） | 文档组 | 页 | 正文 | 公式 | 表格 | 区域总数 |
|---|---:|---:|---:|---:|---:|---:|
| `omnidoc16_10` | 123 | 165 | 1,804 | 352 | 72 | 2,228 |
| `omnidoc16_50` | 613 | 739 | 7,514 | 1,057 | 289 | 8,860 |
| `omnidoc16` | 1,226 | 1,602 | 16,520 | 2,066 | 665 | 19,251 |

也可以只传 `--suites omnidoc16 --ratio 0.1`。命令行比例会覆盖本次所有套件。固定种子下三个规模逐级包含，区域数量随文档长度变化。只测部分样本时，在准备阶段也使用相同比例，脚本会先抽样再下载和裁剪。默认不联网，`--dry-run` 需要本地标注，仅预览数量和缺图数。首次下载需安装项目的 Paddle 可选依赖并确保目标目录可写。

原始标注按 SHA-256 校验，选中页的摘要、页名和区域坐标写入运行目录的 `manifest.jsonl`，裁剪图存入同目录 `crops/`。使用相同路径和配置可续跑。该全量套件与已有 `mini`、`full` 和训练池可能重叠，单独报告结果。使用 LoRA 时仍会检查训练文档组重叠。离线迁移请复制原始标注和 `images/`，无需生成旧版 mini 或 full 清单。

## 数据迁移、规模和划分

权重、真实数据和历史预测均不随 Git 分发。**已有数据的机器**可打包冻结清单、引用的图片和排除清单。默认只打包 mini 和 full，`--out` 指向新文件。保留原目录结构，包含合成对照引用的两处 `runs/` 图片目录，不含模型、日志或预测。请在有使用权限的机器之间传输。

```bash
# 已有各套数据的机器
python scripts/pack_server_data.py --suites smoke,dev,mini,full,cf,real,virgin,virgin_v2,context \
  --out runs/ocr-dev-bench.tar
sha256sum runs/ocr-dev-bench.tar

# 将 tar 复制到服务器后，在新的 dev 工作树根目录解包
tar -xf /path/to/ocr-dev-bench.tar
python scripts/run_matrix.py --suites mini,full,cf,real,context --prepare-only
```

**仅有原始数据时**，将 `CHAOS-Bench/CHAOS-Bench`、`VisCGEC/dataset`、`OmniDocBench` 和 `Real5-OmniDocBench/Real5-OmniDocBench-Screen-Photography` 放在 `data/benchmarks/raw/` 下。先构建 mini，再构建 full，以便排除开发组。

```bash
python scripts/run_matrix.py --suites mini,full --prepare-only
python scripts/build_table_struct_bench.py
python scripts/run_matrix.py --suites dev,mini,full,cf,real,context --dry-run
```

缺少历史 `cross_task_pilot` 或 `mitigation_eval` 时，原始构建器会缺少合成对照。实际数量以命令打印和生成的 `summary.json` 为准。`virgin` 两个历史子集需迁移已有清单。`--prepare-only` 在清单存在时复用。放大或改变抽样时，复制 [full 构建配置](../configs/hncd_full.yaml)，调整各来源的 `*_lock_pages` 和 `*_lock`，指定独立目录并保留 `exclude_manifests`。可用页数受去重、裁剪质量和实拍配对限制。现有 `full` 已覆盖可用 CHAOS 非开发页，进一步扩容需要新增来源。

| 套件 | 本地清单规模 | 解释 |
|---|---:|---|
| `smoke` | 12 | OCR、公式、表格各 4 张。使用开发模板，只检查程序。 |
| `dev` / `mini` | 391 / 375 | 开发集与旧留出集。 |
| `full` | 2,517 | 1,980 文字、272 表格、265 公式，935 个组。与 mini 开发集和 full 训练池按组和图像路径隔离。 |
| `cf` / `real` | 92 / 29 | 反事实表格与真实表格。真实表的 29 组都在当前 full 训练池，不能用于该池训练的 LoRA 留出评测。 |
| `context` | 160 | 家族 4–7 的 128 个嵌套公式、32 个跨行表格。 |
| `virgin` / `virgin_v2` | 240 / 232 | 历史盲测子集，已用于研究。`mini`、`virgin` 和 `virgin_v2` 的组均包含在 `full` 内，不合并统计。 |

**接入自有大清单**时，可用 `--dataset-config` 加载[数据 YAML](../configs/datasets/server_example.yaml)。其中 `manifest`、`image_root` 与 `exclude` 相对套件 `root`，缺省时相对 `bench_root`。详见[挂载、分组抽样和复跑示例](EXPERIMENT_TRACKING.md)。文件为逐行 JSON，要求唯一 `sample_id`、文档级 `group_id`、`image`、`source`、`task`、`quadrant` 和 `gt`。`task` 为 `text/table/formula/document`。正常清晰与退化图分别使用 `Q2_normal_clear`、`Q3_degraded_normal`。异常图用 `Q1_faithful` 并提供 `spans` 列表，每项包含 `visible` 和 `prior`，允许无整图真值。无片段的结构反事实图仅计表格指标。英语补充 `lang: en`。固定模型参数后可在 `models` 下添加已有架构的其它快照，使用不同名称。新增架构需要接入适配器和验证网格与缓存。

## HNSD 和五个训练对照

先准备 `full_suite/full_train_pool.jsonl`。本地有 711 条训练池记录，训练脚本还会过滤超长样本。单独运行以下步骤可训练两个 Paddle 模型的六组 LoRA。用不同卡分别启动时，每个进程只运行自己的模型。基础权重保持冻结，`--preset all` 不自动训练。

```bash
python -m pip install peft==0.20.0
set -e
for model in paddle16 paddle18; do
  path="$OCR_MODEL_PADDLE16"
  if [ "$model" = paddle18 ]; then path="$OCR_MODEL_PADDLE18"; fi
  for mode in plain_sft sft_ref_kl vcsd_2d hnsd_full plain_sft_notypo hnsd_zero_typo; do
    python scripts/train_hnsd.py --config configs/hnsd_train.yaml --model-path "$path" \
      --output-root "runs/lora/$model" --mode "$mode"
  done
done

CUDA_VISIBLE_DEVICES=0,1 python scripts/run_matrix.py --suites full --models paddle16,paddle18 \
  --methods baseline --lora-root runs/lora --output-root runs/lora_eval
```

`--lora-root` 会同时测基础模型和每个 `<model>/<mode>/final_adapter`，要求本次训练保存的 `training.jsonl` 和 `resolved_config.yaml`。基座路径要和训练时一致。任一适配器的训练组或图片路径和评测重叠时，整次比较停止。默认训练配置在 full 不存在时会回退到 mini 训练池，做正式实验前请核对 `train_hnsd.py --dry-run` 的实际路径。

## 分数据集查看结果

打开输出目录的 `summary.md`，按套件和数据集查找。每个数据集下分别比较 OCR、Formula、Table、异常片段和推理开销。清晰的 OmniDocBench 与实拍的 Real5-OmniDocBench 分开统计。不同抽样比例、开发集和测试集也分开报告。

| 文件 | 每行或每份报告的范围 |
|---|---|
| `summary.csv` | 套件 × 数据集 × 模型 × 方法。每行有独立的任务分母、配置摘要和预测编号。 |
| `by_task.csv` | 进一步按清单的 `source`、`task` 和 `quadrant` 拆分。例如查看 OmniDocBench 1.6 的原始来源标签，或只比较退化文字。 |
| `experiments/<id>/datasets/` | 每个套件中的每个数据集各一份 Markdown 和 CSV，可单独分享。 |
| `suite_summary.csv` | 原先跨来源的套件汇总，保留旧列和顺序，依赖旧版 summary.csv 的脚本可改读此表。 |

### 指标定义

**OmniDocBench、OmniDocBench 1.6 和 Real5-OmniDocBench** 的正文和独立公式分别以 `text_edit` 和 `formula_edit` 为主，越低越好。两者沿用 [OmniDocBench Edit_dist 的按页聚合](https://github.com/opendatalab/OmniDocBench/blob/main/src/metrics/cal_metric.py#L333-L365)。每个任务在每页内将各区域的 Levenshtein 距离求和，除以各区域真值和预测两者中较长长度的总和，再对有标注的页等权平均。分母对应的页数见 `text_edit_pages` 和 `formula_edit_pages`。同页两个区域分别错 3 和 0 个字符，较长长度分别为 4 和 6 时，该页 Edit 为 0.3。若另一页全对，两页平均为 0.15。

页面标识优先用 `meta.parent_page`，再用 `meta.source_image` 或 `meta.page_index`。三者都缺失的旧清单按每条样本一页计算。自建清单应保证页标识在同一数据集内唯一。一个文档组可能包含多页。

矩阵使用真值框裁剪和已配对的区域。[本地预处理](../src/ocr_mech/metrics/omni_edit.py) 参考[上游实现](https://github.com/opendatalab/OmniDocBench/blob/main/src/core/preprocess/data_preprocess.py)，正文移除标点、空白并转换简单行内公式，独立公式处理 LaTeX 定界符、编号与排版命令。复杂 TeX 的处理可能与上游不同。公式只做字符串评测，无需额外评测模型或 TeX 渲染。跳过 CDM、整页匹配和阅读顺序，不生成 [OmniDocBench 官方总分](https://github.com/opendatalab/OmniDocBench/blob/main/configs/end2end.yaml) 或 [Real5 榜单总分](https://huggingface.co/datasets/PaddlePaddle/Real5-OmniDocBench)。

**其他来源和历史对照** 按矩阵中的任务报告，不能直接当作原始榜单成绩。

- **OCR 正文** 只统计 `task=text` 且有整段真值的样本。`ocr_n` 为分母，`ocr_cer` 是逐条 CER 的算术平均。`ocr_exact` 和 `ocr_exact_rate` 为文本空白规范化后的完全匹配数与比例。只有异常片段标注的样本仅贡献片段指标，不计入正文 CER。
- **Formula 公式** 的 `formula_n`、`formula_cer`、`formula_exact` 和 `formula_exact_rate` 单独统计。后面三项使用项目的 [LaTeX 规范化规则](../src/ocr_mech/metrics/formula_metrics.py)。`formula_raw_cer` 仅按普通文本处理空白。完全匹配不能判定数学等价。
- **Table 表格** 看 `tables`、`teds` 和 `teds_s`。有整表真值才用[项目的表格解析和树编辑实现](../src/ocr_mech/metrics/table_teds.py)计算。整页任务另计 `document_cer`。没有对应标注的分数在 CSV 中留空。
- **异常片段** 的 `recall` 以 `spans` 为分母。文字或公式 CER 均按真值长度归一化，插入多时可以超过 1。汇总率使用小数。不同来源的汇总值不能直接平均。
- [CHAOS-Bench](https://github.com/Tencent-Hunyuan/HunyuanOCR/tree/main/benchmarks/CHAOS-Bench) 在这里用标注片段的字符串命中率衡量忠实识别。矩阵对 [VisCGEC](https://github.com/xiaoAugenstern/VisCGEC) 同样关注可见文字，未运行原始语法纠错 P/R/F0.5 评测。合成样本、上下文事件和反事实表格沿用本项目协议。

### 只用已有预测补表

```bash
# 改成原实验的 --output-root，重建全部已完成评测，生成 reports/index.md
python scripts/report_matrix.py --output-root runs/scale --all
# 也可只重建最新汇总对应的实验，或追加 --experiment 指定实验编号
python scripts/report_matrix.py --output-root runs/scale
```

重建读取归档的配置、记录、原汇总、选中样本的 `manifest.jsonl` 和合并后的逐图预测。无需模型、GPU、原图或原始数据清单。新表写到 `reports/<id>/`，原实验目录保持不变。脚本核对 YAML 和样本清单摘要、样本 ID 以及预测实验编号集合。旧预测若已被替换，先恢复对应缓存。仅剩汇总 CSV 时无法计算缺失的分任务指标。

## 输出与恢复

用 [实验索引与配置快照](EXPERIMENT_TRACKING.md#从一行指标找到原配置) 追溯每次运行。汇总中的 `sample_ratio` 表示数据抽样比例，`ratio` 仍表示相对耗时。

- 默认 `runs/server/summary.csv` 和 `summary.md` 按数据集汇总本次命令选中的组合。各模型目录有 `run.json`、分片、合并后的逐图 JSONL 和各方法的 `.score.json`。多个独立作业请指定不同 `--output-root`。
- `recall` 对异常片段计数，`clear_text_cer` 和 `degraded_text_cer` 仅算正常文字。`suite_summary.csv` 中的 `clear_cer` 和 `degraded_cer` 沿用旧综合口径，受 HTML/OTSL 差异影响。跨架构优先看分任务指标，Omni 系列使用 `text_edit`、`formula_edit`、`teds`、`teds_s`。公式规范化是字符串规则，无法判定数学等价。无分母的汇总格留空。`context` 的事件命中数按类型写入评分 JSON，表格事件仅解析 Paddle OTSL。
- 文本、公式、表格分别给 512、1,024、4,096 个新 token。`at_limit` 记录触顶数量。`ratio` 以同模型基线为分母，重排时间加上使用的候选生成耗时，未计一次性校准。短样本含预热，不能据此推断吞吐。
- 中断时原命令重跑。相同清单、参数、权重路径与分片数下按样本续跑。只重算评分时加 `--merge-only`，保持模型环境变量、方法、卡数和清单不变。缺片、重复 ID、错分片或配置变化时停止。更换代码、输入图、远端模型版本、模板或 GPU 数后使用新输出目录，清单摘要不覆盖图片内容。

## 2026-12-26 本机验收

Python 3.11、RTX 5070 Ti 单卡、冻结基座，矩阵种子 `20261224`。权重版本按 `model.safetensors` 的 SHA-256 前 16 位标识。

| 验证对象 | 范围 |
|---|---|
| ToyAdapter | `toy` 配置，种子 20261223，核对 72 张行为输出，依序完成 exp1–4。 |
| PaddleOCR-VL-1.6 `85a479d506a11e72` | `smoke --limit-per-task 1` 下原有 36 组分别完成三条预测，含追加方法续跑。HNSD 仅以训练池一条样本、种子 20261225 测过一次优化、保存及加载后的基线和 DS-DCD+。 |
| PaddleOCR-VL-1.8 `f81de9c1db9fa5ef` | 三条合成输入验证 baseline、MV-HLC、DS-DCD+、OACD-Mean。 |
| OvisOCR3 `aa2311c6b22b07cf` | 三条合成输入验证 baseline、MV-HLC、OACD-Mean。强制重放诊断显示 DSHA 不可用，已从计划排除。 |
| OXR-1.0 `795bb2f1faac579f` | 三条合成输入验证 baseline、MV-HLC、DS-DCD+、OACD-Mean，另以短生成诊断覆盖后缀重放。 |

BVCE 专项验收使用上表两款 Paddle 模型。每款模型用 `--preset bvce` 运行全部 12 张 `smoke` 图和两张已知出现候选分叉的反事实表格，共 112 条预测。两张表格的全局 BVCE 和 C3E 转录、候选选择与候选分数均与原专项脚本缓存一致。用归档 YAML 重新评分后配置摘要一致。定向选样仅检查分支执行与结果一致性。

OmniDocBench 1.6 验收使用 PaddleOCR-VL-1.6 冻结基座、默认种子和 `--limit-per-task 1`，基线与 BVCE-C3E 各完成正文、公式、表格三条预测。三个规模的计数由完整标注核对，未做全量推理。

以上只确认程序执行，未验证所有干预在每个样本都触发。9 套数据清单完成本地打包、解包和路径检查。双分片合并用 CPU 测试数据验证。未执行真实多 GPU 调度、全量模型推理、完整 LoRA 训练或真实模型的 exp1–4 复测。

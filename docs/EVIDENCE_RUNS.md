# 冻结 OCR 机制和干预的复核入口

[传统 OCR 与冻结 VLM 的实验结果](records/2026-12-28-classical-results.md) · [用自己的图片试字形复核](records/2026-12-28-classical-replay.md#用一张图) · [英文预定比较](records/2026-12-28-classical-plan.md)

[最新简报](records/2026-12-28-progress.md) · [两份 mini 逐项对照](records/2026-12-28-mini.md) · [完整实验和反例](records/2026-12-27-evidence.md) · [论文定位](records/2026-12-27-positioning.md) · [上一版实验协议](FROZEN_OCR_PROTOCOL.md)

## 快速核对

**只看计分。** 从仓库根目录使用下方 Python 环境。下列命令只需已保存的汇总表，不加载模型权重与原始图像。比较 3 款模型在 2 份清单各 10 项指标上的原始转录、单次生成后核对、联合核对及可选保护。输出为 `runs/evidence/final-mini.md` 及同名 CSV。表内的链接按输出位置生成。第二行检查分数与仓库内简表逐字节一致。

```bash
python scripts/report_final_mini.py --scores docs/records/evidence/final-audit-scores.csv
cmp runs/evidence/final-mini.csv docs/records/evidence/final-mini.csv
```

**只重跑手上的图片。** [最新单图入口](#字形复核的两个起点)默认对段落先做联合复核。加 `--single` 从一次生成直接检查字形，不调用 PP6。以手写行、表格或公式为输入时，请先核对[输入范围](#只用自己的图)。[前文缓存干预](#不给候选与词框复读后一次出现的词)仍是单独实验。

**复算三款模型的原生计分。** 使用下面的模型路径、字体和原始清单。先跑两个起点，再在[同一批原读](#相同原读上的完整比较)上比较改字步骤，最后[核对所有修改](#字形复核的两个起点)。复算时 `--cached` 仅验证完整本地记录。没有缓存时先执行生成命令。没有用测试服务器的数据调参。

## 其他入口

- 给定一张行图或一个文档块，用[单图入口](#只用自己的图)。对居中的一行，`grid_line` 只使用原 VLM，`revised` 还会调 PP6 检查分歧字段。
- 只做段落的整词核对，先看[从单字证据到整词](#从单字证据到整词)。同一脚本也能处理单行、单词、公式或表格。
- 段落还可用[同图字形核对](#只用当前段落中的字母)。支持一次生成与原有组合两个起点，可从原图重跑两份 mini。
- 对原 375 项和开发 391 项同时比较两种预算，用[相同原读上的完整比较](#相同原读上的完整比较)。
- 复核原来选定的各数据集指标，用[原 375 项 mini](#直接跑原来的-375-项-mini)，从原图重跑原读、两步词图和当前组合。另 391 张开发图在下面同一小节。完整旧流程及分项对照另见[按原小集核对方法改动](#按原小集核对方法改动)。
- 检验邻行干扰的机制，从[单行主比较](#单行主比较)的清单和[笔迹来源与状态干预](#从像素到状态)开始。双行、词框、标记、符号和整页区域属于不同问题，不能把它们的分数平均成一个结论。

## 运行条件

从仓库根目录启动，使用 Python 3.11 虚拟环境、可用的 CUDA 版 PyTorch 和 `python -m pip install -e '.[dev,paddle]'`。这轮实测 Python 3.11.15、PyTorch 2.13.0+cu130、Transformers 5.14.1，单张 RTX 5070 Ti 16 GB。权重保持冻结。生成的清单、图像、每条转录、激活和模型都留在本机。发布表只使用汇总数。已有模型和原始数据的位置可以自行指定。下文采用现有的本地目录结构。

| 资源 | 标识 |
|---|---|
| PaddleOCR-VL-1.8 | 单文件权重 SHA-256 `f81de9c1db9fa5efcc0e7b330ae139303293706c071bbaeea2b0e8cd21c66b61` |
| PaddleOCR-VL-1.6 | 单文件权重 SHA-256 `85a479d506a11e724e7285d395c551be69f41dbc16b6342d3cacfb189aed71db` |
| OvisOCR3 | 单文件权重 SHA-256 `aa2311c6b22b07cf3afe9aac6e8bcb02a2b19dd8671b2a91d0b144071577e600` |
| PP-OCRv6 | [模型版本及各文件摘要](../src/ocr_mech/adapters/ctc.py)，加载前核对 |
| 参数 | [server.yaml](../configs/server.yaml) 的原生对话模板，SDPA、bfloat16、贪心，文字上限 512、公式 1024、表格 4096。矩阵种子 20261224。单独的词和起止实验有各自预算。 |

以下假设已按[原数据准备步骤](FROZEN_OCR_PROTOCOL.md)生成历史小集、真实行和本地文档。只用自己的图时，设置所需模型和依赖后即可跳到[单图示例](#只用自己的图)。只跑 mini 时无需准备 CASIA 或构建下面三个行集。CASIA-HWDB2-line 来自固定的 Teklia 文件。手写行复验校验上游文件摘要，不需要再做开发抽样。初次验收先按 [AGENTS.md](../AGENTS.md) 跑 Toy 和 Paddle 1.6 smoke，检查基线，再逐项跑四个干预。不要沿用不一致的模型目录、清单、运行精度或旧生成历史。多次评分可以复用相同的已完成轨迹。重新跑实验应使用单独输出目录，避免并发写同一套件和方法。

```bash
source .venv/bin/activate
export HF_HUB_OFFLINE=1
export OCR_MODEL_PADDLE16=runs/local-model
export OCR_MODEL_PADDLE18=/mnt/g/models/paddleocr-vl-18
export OCR_MODEL_OVISOCR3=/mnt/g/models/OvisOCR3
export OCR_MODEL_PP6=runs/tri_audit/pp6
export OMP_NUM_THREADS=2
export PYTHONPATH="runs/tri_audit/registration_deps:runs/tri_audit/dataset_scores/deps:${PYTHONPATH:-}"
root=runs/evidence
models=paddle18,paddle16,ovis
validation=runs/single_vlm/validation.parquet
testfile=runs/tri_audit/casia-test.parquet
python -m pytest -q
python scripts/build_evidence_holdout.py --validation "$validation"
python scripts/build_line_transfer.py --test "$testfile"
python scripts/build_line_recheck.py --test "$testfile"
```

### 先做四阶段验收

以下命令中的配置文件各指向单独的输出目录。先对 `configs/toy.yaml` 执行前两条，检查行为转录后再按顺序执行其余四条。完整通过后，改为 `configs/smoke.yaml` 重复同一流程。在 1.8 上另用 `export OCR_MODEL_PATH="$OCR_MODEL_PADDLE18"` 及 `profile=configs/smoke18.yaml` 依次执行准备、行为与四阶段命令。下游三模型矩阵使用前面的模型变量，smoke CLI 另读 `OCR_MODEL_PATH`。本轮将 Toy 与 1.6 两份配置展开后仅把输出目录改到 `runs/evidence/evidence_toy` 和 `runs/evidence/evidence_smoke`，便于保留已有结果。运行前应确认各目录独立。

```bash
export OCR_MODEL_PATH="$OCR_MODEL_PADDLE16"
export OCR_FONT=/mnt/c/Windows/Fonts/msyh.ttc
profile=configs/toy.yaml
ocr-mech prepare --config "$profile"
ocr-mech run --config "$profile" --stage behavior
# 检查 behavior/transcriptions.parquet 和排除原因后继续。
ocr-mech run --config "$profile" --stage exp1
ocr-mech run --config "$profile" --stage exp2
ocr-mech run --config "$profile" --stage exp3
ocr-mech run --config "$profile" --stage exp4
```

- **ToyAdapter** 使用 CPU、float32、`glyph-v1`、种子 20261223，72 张清晰图中 48 张转录全对。四元组的 48 张中全对 24 张，普通及交换对照 24 张均全对。行为与四阶段均完成。第一阶段选择层 1 和 0，之后分别得到 2,064 条激活替换、768 条注意力头和 576 条路径结果。
- **PaddleOCR-VL-1.6 smoke** 使用表中相同权重、GPU、bfloat16、eager 注意力、种子 20261223。清晰图 72 张均全对。12 个四元组中 `q00000`、`q00011` 的查询位置或视觉网格不一致，排除在对齐分析之外。行为与四阶段均完成。第一阶段选择层 12 和 17，之后分别得到 6,384、3,072、384 条记录。第二阶段保留层 12 和 15，第三阶段在这两层进行头替换。
- **PaddleOCR-VL-1.8 smoke** 在[独立配置](../configs/smoke18.yaml)下用与 1.6 相同的精度、种子和清单。行为和四个阶段均完成。清晰图全对 72/72，两款 Paddle 的输入和排除的两个四元组均一致。第一阶段也选到 12 和 17 层，第二阶段保留 12 和 15 层。第二至四阶段分别有 6,384、3,072、576 条记录。Toy 和两版 Paddle 各有 48 条联合干预。这批小样只验可运行性，不能从清晰图推断真实场景的误写率。
- **OvisOCR3** 完成下述真实图转录与专门的缓存干预。它的混合注意力结构有单独的卷积和递归状态，本轮未对它运行上述四阶段 smoke。全量服务器配置也没有参与本地选法。

## 只用自己的图

[当前组合](records/2026-12-28-checked.md)用 `read_checked.py`。模型可选 `paddle18`、`paddle16` 和 `ovis`。范围选 `line`（居中一行）、`word`（完整单词）、`paragraph`（正文）、`formula`（公式）或 `table`（表格）。单行、单词和正文需要 PP6。只转录指定的范围，程序不判断用户要一行还是多行。读每行 JSON 的 `pred` 得到最终文字，`method` 标明启用的规则。正文中，`original` 是原读，`strict` 是两步词图，`checked_changes` 只列追加复核接受的词内改动。另有带回原句的改动、末行保护与实际调用次数。用于限制单行的画面与原图不同，若要逐字对照，需另跑原读。

```bash
python scripts/read_checked.py --model paddle18 --scope line data/benchmarks/public_mini/hwdb/hwdb_00117.png
python scripts/read_checked.py --model paddle18 --scope paragraph data/benchmarks/mini_suite/crops/chaos_466_s0.png
```

[两步词图](records/2026-12-27-evidence-mini.md)使用 `read_evidence.py`，正文结果还会保留修订版。和当前组合相比，只有正文的读法不同。若只想测试单模型的正文插空，可用[不加载 PP6 的入口](#只让原-vlm-改动整段里的字母)。

```bash
python scripts/read_evidence.py --model paddle18 --scope line data/benchmarks/public_mini/hwdb/hwdb_00117.png
python scripts/read_evidence.py --model paddle16 --scope paragraph data/benchmarks/mini_suite/crops/chaos_169_s0.png
```

要选择单个对照或早期方案，使用下列入口。

[单图入口](../scripts/read_frozen.py)只需要上面的模型环境变量及已有权重，可以跳过建库步骤。每个路径指向一张已经裁好的图，用户指定图中哪部分是任务目标。一次调用可按顺序传多张同类图，每张单独解码，输出一行 JSON。换成自己的路径或使用下列本地例子。

```bash
python scripts/read_frozen.py --model paddle18 --scope line --method revised \
  data/benchmarks/public_mini/hwdb/hwdb_00117.png
python scripts/read_frozen.py --model paddle18 --scope paragraph --method review \
  data/benchmarks/mini_suite/crops/chaos_194_s0.png
python scripts/read_frozen.py --model paddle18 --scope line --method line_prefilter \
  data/benchmarks/public_mini/hwdb/hwdb_00117.png data/benchmarks/public_mini/hwdb/hwdb_00121.png
python scripts/read_frozen.py --model paddle18 --scope line --method filtered_fields \
  data/benchmarks/public_mini/hwdb/hwdb_00117.png
python scripts/read_frozen.py --model paddle18 --scope line --method local_line \
  data/benchmarks/evidence_lines/hwdb_00046.png data/benchmarks/evidence_lines/hwdb_02432.png
python scripts/read_frozen.py --model ovis --scope paragraph --method block_check \
  data/benchmarks/text_coverage/coverage_photo_1369_052.png data/benchmarks/text_coverage/coverage_photo_1262_007.png
python scripts/read_frozen.py --model ovis --scope word --method confirmed \
  data/benchmarks/word_regions/crops/chaos_blk_141_s0_w0.png
python scripts/read_frozen.py --model paddle18 --scope word --method support_ctc \
  data/benchmarks/word_regions/crops/sibling_chaos_009_0.png
```

- `line` 只适用于目标为居中单行的输入。`line_prefilter` 在生成前判断是否遮掉邻行，一次原生解码。`grid_line` 额外检查竖线，`spanning_line` 同时检查它们在纸面上的跨度。对应的联合检查为 `grid_fields` 与 `spanning_fields`。`clipped_line` 和 `ruled_line` 用原读与遮挡后的读法做选择。若想用 PP6 复核字段，分别选 `filtered_fields`、`clipped_both`、`ruled_both`。
- `word` 为已定位的一个英文单词。可用 `separated` 或更保守的 `confirmed`。[`confirmed_insert` 和 `confirmed_edit`](records/2026-12-27-word-length.md)另检验漏字和多字。[投票数和独立核读](records/2026-12-27-word-support.md)分别用 `support_three`、`support_four` 和 `support_ctc`。后者读一次 PP6，只有分歧满足条件才调用其余五张图，`transformed_views` 记录张数。`single_ctc` 仅以 PP6 作单字母改读，`equal_ctc` 和 `gap_ctc` 分别限制编辑类型或放宽同意票数。[`gap_once`](records/2026-12-27-word-literal.md) 在触发时只多读一张中间插空图。只需字母时，`literal` 允许剥去原读中单独出现的一层特定下划线语法，`literal_gap` 则在 `gap_once` 后剥去该语法。计分表中的 `literal_raw` 和 `literal_gap_once` 分别对应这两个方法。`review` 仍映射到仅用 VLM 的 `confirmed_insert`。单词协议会去掉所有空白，最多生成 48 个 token。
- [`aligned_local`](records/2026-12-27-aligned-words.md) 只用当前 VLM 在一处争议字附近和远处插入间隔，比较同一候选在两种分段下受遮挡的影响。`aligned_local_confirmed` 还要求与原确认版相同。两者都先读原图和五张变体，另记 `verification_views` 为额外打分的图片数，定位成功为九张。原读与中间插空图都没有发生合格单字母分歧时为零。
- `paragraph` 可单独用 `paragraph_coverage` 查漏，也可用 `paragraph_scope` 合并边缘与漏行复核。后者会加载 PP6。检查裁到边界的多余行可以只用 `edge_only` 或 `edge_extent`，英文区块中的字母改写可用 `printed_agreement`。表格 `table` 和公式 `formula` 可用 `document_guard` 或 `document_extent`，表格另有防止排版误改的 `document_evidence_preserve` 和 `document_extent_preserve`。这些多行和结构化方法是实验候选，存在负结果。
- [`paragraph_prefix`](records/2026-12-27-paragraph-prefix.md) 只在疑似原读过短时复读一次整段。若开头相符、宽度和新增内容通过检查，保留第二次完整输出。`prefix_grid` 把候选改为原网格路径的输出，`prefix_recovery` 和 `prefix_anchors` 联合分读和两档放大。后三者均可能调用 PP6，只有 `paragraph_prefix` 限定为单模型且至多两次解码。
- 正文、公式和表格可比较[同图多网格选择](records/2026-12-27-grid-choice.md)。`protected` 对原来的选择加保护。只根据第三个网格上两条已有路径的分差作选择可用 `independent_grid`、`third_positive`、`midpoint`，`local_b` 仅按局部上下文选第二种读法。上述方法无需在第三个网格重新自由生成。`third_equal`、`third_confirmed`、`local_bc` 和 `local_letters` 使用第三次读法。方法名中的 independent 只说明用了另一张图作判断，三种图都来自同一份像素。
- [`paragraph_rows`](records/2026-12-27-paragraph-rows.md) 也是单一模型。按折算字宽检查可能漏行的原读。对整图重读失败或到达上限且持续重复的情况，尝试逐行复核。`trace.paragraph_rows` 会报告触发原因、额外生成次数和结果来源。该项保留为独立对照。
- [`local_line`](records/2026-12-27-local-sites.md) 对居中一行使用 `grid_line` 的遮挡判断。触发后做两次视觉编码，仅把处理器输入有变化的位置换成遮挡图的特征，单次生成。无需 PP6。
- [`block_check`](records/2026-12-27-block-check.md) 接受完整正文框，依次检查逐行、扩写、边缘和网格读法。对最后的字母分歧使用原 VLM 在词内插空确认。加载 PP6，实验入口仍将同图各个候选都算完，不能据此宣称省时。
- 所有范围均支持 `baseline`、固定的 [`review`](records/2026-12-27-scope-review.md) 和后续的 [`revised`](records/2026-12-27-revision.md)。两版都根据调用者给出的范围选择方法，`requested` 记录请求，`method` 为实际执行的方法。参数 `--device cpu` 适合小规模核对。输出 `pred` 是最终读法。`original` 只在运行了原读时出现。`pp6_configured` 表示方法配有 PP6，`pp6_forwards` 是本图实际调用次数，每次可能含多个条带。`trace` 记录路径、遮挡及截断状态。方法无需清单、参考文字和样本 ID。

### 复核单图入口

完成后面的 `grid`、`docs` 的全部复核读法和 `word-control` 后，按模型和来源各取两个图。若有改动和未改动两种情况各取一例，组内按 ID 的固定散列排序。五种范围先统一指定 `review`。完成 `word-once` 和 `block-check-docs` 后，再统一指定 `revised` 复核。各自按同一规则选图，原图是单图入口的唯一输入内容。检查对照读法、实际输出、PP6 调用和像素摘要。这里有意抽取改动，不能用抽样一致率估计方法准确率。

```bash
python scripts/verify_frozen_reader.py --root "$root" --output "$root/reader-check.csv"
python scripts/verify_frozen_reader.py --root "$root" --policy revised --output "$root/reader-revised.csv"
```

[真实图像重放表](records/evidence/reader-replay.csv)包含两种策略各 24 个模型、范围、来源组合。每种策略都重现了预期的 48 个输出，分别有 18、22 个输出有别于原读。每种策略的 36 个可同时比较原读的请求也都一致。首次写入 `review` 的依据文件时，路径键未转为字符串，已修正并重新执行，先后生成的主表逐字节一致。

### 直接跑原来的 375 项 mini

**用当前组合从原图重跑三款模型。** 需要三款模型和 PP6、原始清单 `mini_suite/mini_paddle_lock.jsonl` 及图像、[固定版本的上游评分脚本](FROZEN_OCR_PROTOCOL.md)。无需先运行词图、缓存干预或其他评测。第一条只查配置、清单和评分依赖，第二条从图像生成，第三条从新产生的记录核对输出。每图保存结果，意外中断后再次执行第二条即可续跑。若更换模型、输入或代码，请指定新目录。

```bash
upstream=runs/tri_audit/dataset_scores
python scripts/benchmark_checked_mini.py --plan --upstream-root "$upstream"
python scripts/benchmark_checked_mini.py --output "$root/checked-direct" --upstream-root "$upstream"
python scripts/benchmark_checked_mini.py --cached --output "$root/checked-direct" --upstream-root "$upstream"
```

`checked-direct/scores.csv` 每行给出同一个模型、同一任务的 `baseline` 原读、`spaced` 两步词图和 `score` 最终读法。只有段落任务三种读法才可能不同，其他任务后两列用同一份预测。单行需要另外读一次原图。增量相对原读，字段名前缀 `vs_spaced_` 表示相对两步词图。差值 `delta` 始终是新值减原值，收益 `gain` 统一以正数表示进步。组交换和 Holm 校正只针对原读与主读法的 30 项比较。附加模型开销为实际记录的 PP6 前向次数。

[另 391 张开发图和来源重叠复算](records/2026-12-28-checked-direct.md)使用同一入口，分开落盘。下列审计需要上面的 375 图也已完成。输出 `distinct.csv` 分别给出去掉共有文档后的两套指标，`increment.csv` 为未排除文档时正文相对两步词图的增量，`targets.csv` 为同批的整词边界与改动位置，`panels.csv` 保存原读和复核的配对结果。上面的默认参数相当于 `--split lock`。

```bash
python scripts/benchmark_checked_mini.py --split dev --output "$root/checked-dev" --upstream-root "$upstream"
python scripts/audit_checked_mini.py --root "$root" --output "$root/checked-audit" --upstream-root "$upstream"
```

#### 两步词图和更早的对照

**重跑两步词图对照**需要 `mini_suite/mini_paddle_lock.jsonl`、所有图像、四个模型与[原指标代码](FROZEN_OCR_PROTOCOL.md)。以下命令生成 `evidence-mini/scores.csv`，无需之前的实验输出。原读和修订版也同时记录。中断后用相同命令恢复。已有完整输出时加 `--cached` 进行逐例核对与复算，不会启动模型。

```bash
upstream=runs/tri_audit/dataset_scores
python scripts/benchmark_evidence_mini.py --output "$root/evidence-mini" --upstream-root "$upstream"
```

在下文的 `mini-direct` 和 `distributed` 都完成后，可在同一条命令后加 `--cached --audit-root "$root"`，额外验证原读、修订版和两步词图是否与旧实验一致，结果另存为 `audit.csv`。独立运行不需要这两个目录。

**如果只复核修订版**，可用[此前的独立运行](records/2026-12-27-mini-direct.md)。需要历史 `mini_suite/mini_paddle_lock.jsonl` 和图像、前述四个本地模型，以及按[旧协议](FROZEN_OCR_PROTOCOL.md)准备好的上游指标代码和依赖。第一条命令无需历史输出。原读与修订版均由单图入口生成。每款模型 10 个分母，原读和修订版共 60 行分数存在 `mini-direct/scores.csv`。中断时用相同参数继续。只复算已有结果时追加 `--cached`。

```bash
upstream=runs/tri_audit/dataset_scores
python scripts/benchmark_frozen_mini.py --output "$root/mini-direct" --upstream-root "$upstream"
```

若另有 `legacy`、`history/vis_check`、`paragraph-rows` 和 `block-words` 的完整记录，可在完成后做逐项核对。两处读法不同的数量为 `original_drift` 与 `pred_drift`，表中保留直接运行的得分，写入 `mini-direct/audit.csv`。每个来源的同一对比较共享 PP6 推理次数。

```bash
python scripts/benchmark_frozen_mini.py --output "$root/mini-direct" --upstream-root "$upstream" \
  --cached --audit-root "$root"
```

用同一份直接推理结果做[逐组删除与配对交换](records/2026-12-27-mini-stability.md)。无需历史矩阵。结果中 `gain` 始终以正值代表改善，单位是原始分数。保留 `groups` 和合并同一文档后用于重算的 `sources`。

```bash
python scripts/score_mini_stability.py --direct "$root/mini-direct" --upstream-root "$upstream" \
  --output "$root/mini-stability.csv"
```

## 单行主比较

只运行主小集时用以下一组命令。矩阵按模型、方法、样本 ID 保存，合并前的 `shard` 文件不能当完整结果。对照所需的 `window_audit`、`center_audit` 额外保留了拒绝的候选，计算成本应以单独的计时为准。所有方法使用相同清单，默认先计算原读。

```bash
controls=span_fusion,cover_lines,evidence_lines,window_audit,center_audit,center_prompt
checks=center_isolated,center_both,clipped_line,clipped_both
filters=line_prefilter,filtered_fields
python scripts/run_matrix.py --dataset-config configs/datasets/line_transfer.yaml \
  --output-root "$root/transfer" --models "$models" \
  --suites vis_transfer,hwdb_test8,hwdb_passage --methods "$controls,$checks,$filters"
python scripts/evidence_ctc.py --matrix "$root/transfer" --suites vis_transfer hwdb_test8 hwdb_passage
python scripts/review_line_fields.py --matrix "$root/transfer" --suites vis_transfer hwdb_test8 hwdb_passage
python scripts/review_line_fields.py --matrix "$root/transfer" --suites vis_transfer hwdb_test8 hwdb_passage --device cuda:0
python scripts/score_field_devices.py --matrix "$root/transfer" --suites vis_transfer hwdb_test8 hwdb_passage \
  --output "$root/field-compare-transfer.csv"
python scripts/score_evidence.py --matrix "$root/transfer" --cohorts transfer hwdb_passage \
  --require-ctc --require-fields --arbitrate --output "$root/transfer-final.csv"
python scripts/score_line_arbitration.py --batch transfer --require-prompt \
  --require-direct clipped_line clipped_both --output "$root/arbitration-final.csv"
python scripts/score_line_dependence.py --batches transfer --output "$root/robustness-test.csv"
```

[设备核验](records/2026-12-27-field-device.md)保留了 CPU 和 CUDA 两次复核。对直接在 GPU 解码的实验，重放应使用同一设备。默认优先使用齐全的 CUDA 记录，若完全没有则按早期 CPU 办法重放。可显式设定环境变量 `OCR_FIELD_BACKEND=cuda` 或 `OCR_FIELD_BACKEND=cpu`。后者会在迁移轮 Ovis 的一张图上触发严格核验，原因是全角逗号的分差跨过了原阈值。其他批次同样用相应矩阵及套件名运行这三条复核命令。

再跑一次 `score_evidence.py` 并加 `--omit-at-limit` 和新文件名，即统一排除任一款 VLM 原读触顶的图。保留全量版本。单模型范围修复可以只调用矩阵的 `clipped_line`，仅一次原生生成的版本为 `line_prefilter`。主表还需要联合方法及独立 PP6 对照。相同套件中同时运行基线和预筛选用于计分，不能用这一整批的墙钟时间估算单个方法的代价。

| 另两轮 | 数据集配置 | 输出子目录 | `--suites` | 计分 `--cohorts` |
|---|---|---|---|---|
| 复核，几何方案开发用 | `configs/datasets/evidence_lines.yaml` | `center` | `vis_followup,hwdb_followup` | `followup` |
| 重检，检查横线和一次生成 | `configs/datasets/line_recheck.yaml` | `recheck` | `vis_recheck,hwdb_recheck` | `recheck` |

这两轮矩阵也用 `$controls,$filters`。重检额外直接运行 `ruled_line,ruled_both`。辅助脚本的套件名用空格分开。第一轮与历史开发组使用离线重放的几何拒改逻辑，迁移轮用直接推理核对 `clipped_line` 和 `clipped_both`。脚本会逐字检查直接读法和离线复放是否一致。历史 726、183、192 行的套件组合见 [score_dataset_metrics.py](../scripts/score_dataset_metrics.py)。[重采样与去尾](records/2026-12-27-dependence.md)保留同一图像的成对关系，原始 CSV 中 AR 越大越好、CER 越小越好。

计时须独占显卡，使用固定的 32 张图，交替方法次序，每张重复两轮。以下命令更换模型和清单即可复用，清单都在 `data/benchmarks/evidence_lines` 下。

```bash
python scripts/profile_frozen.py data/benchmarks/evidence_lines/hwdb_followup.jsonl \
  --model paddle18 --per-task 32 --repeats 2 --output "$root/latency-hwdb_followup-paddle18.json" \
  --methods baseline line_prefilter center_read clipped_line cover_lines clipped_both filtered_fields \
    spanning_line spanning_fields
```

计时时依次将上面的 `hwdb_followup` 换成 `vis_followup`，将 `paddle18` 分别换成 `paddle16` 和 `ovis`，同步更新文件名。[合并六份结果](records/2026-12-27-latency.md)时核对完整复核批的 `line_prefilter` 和 `filtered_fields`、CUDA 字段复核、预测哈希及计时汇总。命令需要三款模型的原配置。

```bash
python scripts/summarize_frozen_time.py --root "$root" --matrix "$root/center" --output "$root/costs.csv"
```

修订版另计一轮，采用相同的 32 张图和两次重复。下例仍需将套件和模型名完整替换，六份齐全后再合并。使用这一轮同测的原读作为分母，与第一轮原读分别保存。完整方法见[计时协议](records/2026-12-27-latency.md#修订版复测)。

```bash
python scripts/profile_frozen.py data/benchmarks/evidence_lines/hwdb_followup.jsonl \
  --model paddle18 --per-task 32 --repeats 2 --output "$root/latency-grid-hwdb_followup-paddle18.json" \
  --methods baseline spanning_line spanning_fields grid_line grid_fields
python scripts/summarize_frozen_time.py --root "$root" --matrix "$root/center" --grid \
  --output "$root/costs-grid.csv"
```

另对[完整区块](records/2026-12-27-printed-time.md)计时。先在 `legacy` 完成原读和 `printed_agreement`。以下命令还需分别将模型与输出文件中的 `paddle18` 改为 `paddle16` 和 `ovis` 各执行一次。每份 CSV 旁会生成一份逐次测量记录，包含输入摘要、图像标识和预测摘要，仅留在本地。复算汇总时保持所有参数，另加 `--cached`。

```bash
python scripts/profile_printed.py --matrix "$root/legacy" --model paddle18 \
  --output "$root/time-block-paddle18.csv"
```

[最终正文入口的计时](../scripts/profile_checked.py)需要完成 `checked` 的图像核验。分别从 CHAOS、OmniDocBench 和 Real5 的原 mini 中按来源组散列选 8 组，每组再按编号散列取一个段落。计时前为每种方法预热一次，各测两轮，每轮内轮换顺序，次轮将次序平移两位。计入单图读取、预处理、生成和校验，前后用 CUDA 同步。模型已驻留显存，计时中不复用识别结果。分别报告每来源 16 次读图的均值和中位数、按 8 个来源组重采样的总耗时比和 PP6 前向次数之和。另核对原读、实际输出和重复漂移。每个模型均需单独运行，替换模型名和文件名。可用 `--cached` 复算。

```bash
python scripts/profile_checked.py --model paddle18 --root "$root" --output "$root/time-checked-paddle18.csv"
```

### 只对首读过密的行再读一次

[备用角度实验](records/2026-12-27-line-retry.md)提供单图入口。加 `--single` 使用单模型，省略时保留同图 PP6 复核。输出首次读法、是否追加、是否采纳以及最终转录。后两条为批量复算，需先完成 `center`、`transfer`、`recheck`、`grid`、`cells` 和双行 `double` 的相应矩阵。两条均可加 `--cached` 检查追加读法缓存并重新计分。

```bash
python scripts/probe_line_retry.py --models paddle18 --image data/benchmarks/evidence_lines/casia_val_05352.png
python scripts/probe_line_retry.py --root "$root" --output "$root/retry.csv"
python scripts/probe_line_retry.py --root "$root" --double --output "$root/retry-double.csv"
```

### 独立生成与格线复算

[重跑检查](records/2026-12-27-grid-replay.md)要求原输出中的 CPU 和 GPU 字段复核、独立 PP6、一般遮挡和旧方法已经就绪。新的 `transfer-fresh` 目录从零执行，不能共享旧预测。最后一条是 441 行在同一目录内进行的程序对照，在下文 `grid` 矩阵完整后运行。

```bash
python scripts/run_matrix.py --dataset-config configs/datasets/line_transfer.yaml \
  --output-root "$root/transfer-fresh" --models "$models" \
  --suites vis_transfer,hwdb_test8,hwdb_passage --methods grid_line,grid_fields
python scripts/verify_grid_replay.py --matrix "$root/transfer" --direct "$root/transfer-fresh" \
  --cohorts transfer hwdb_passage --output "$root/verify-transfer.csv"
python scripts/verify_grid_replay.py --matrix "$root/grid" --direct "$root/grid" \
  --cohorts grid_check --output "$root/verify-grid.csv"
```

在以上重跑之外，[检查同批内部重复](../scripts/score_grid_transfer.py)还需完成本地 `alignment/validation` 与 `alignment/test` 两份邻行配准。对每个来源，用规范化的八字片段筛掉全部同批相互重复的行，跨两份迁移清单共同检查。只用重跑结果评价 `grid_line` 和 `grid_fields`，同时保留旧方法与 PP6。区间按来源组配对重抽。

```bash
python scripts/score_grid_transfer.py --root "$root" --validation runs/single_vlm/validation.parquet \
  --test runs/tri_audit/casia-test.parquet --output "$root/transfer-unique.csv"
```

### 历史小集

历史批的九个套件将 VisCGEC 与 CASIA 分开评分。在 `center` 生成早期开发组，独立复制到 `history` 以加入后续方法，或直接在 `history` 用相同配置从头生成。下例给出后一种做法。需要运行汉字开发组的脚本时，在 `center` 也生成下述九个套件的基础方法、独立 PP6 及 CPU 字段分数。开发脚本从这个目录读。按列出的 9 个目录复制时，保留 `history` 中另外两个不同的套件，避免两个目录共享可写文件。

```bash
old=vis_check,vis_probe,vis_shift,vis_sibling,hwdb_check,hwdb_repeat,vis_extent,hwdb_extent,vis_cover
oldargs="vis_check vis_probe vis_shift vis_sibling hwdb_check hwdb_repeat vis_extent hwdb_extent vis_cover"
oldmethods=span_fusion,cover_lines,evidence_lines,window_audit,center_audit
python scripts/run_matrix.py --dataset-config configs/datasets/public_eval.yaml \
  --output-root "$root/history" --models "$models" --suites "$old" --methods "$oldmethods,$filters"
python scripts/evidence_ctc.py --matrix "$root/history" --suites $oldargs
python scripts/review_line_fields.py --matrix "$root/history" --suites $oldargs
python scripts/review_line_fields.py --matrix "$root/history" --suites $oldargs --device cuda:0
python scripts/score_field_devices.py --matrix "$root/history" --suites $oldargs \
  --output "$root/field-compare-hist.csv"
python scripts/score_evidence.py --matrix "$root/history" --cohorts lines_726 lines_183 vis_cover \
  --require-ctc --require-fields --arbitrate --grid \
  --methods grid_line grid_fields spanning_line spanning_fields --output "$root/historical-all.csv"
python scripts/run_matrix.py --dataset-config configs/datasets/public_eval.yaml \
  --output-root "$root/history" --models "$models" --suites vis_dev,vis_reserve --methods "$controls,$filters"
python scripts/evidence_ctc.py --matrix "$root/history" --suites vis_dev vis_reserve
python scripts/review_line_fields.py --matrix "$root/history" --suites vis_dev vis_reserve
python scripts/review_line_fields.py --matrix "$root/history" --suites vis_dev vis_reserve --device cuda:0
python scripts/score_field_devices.py --matrix "$root/history" --suites vis_dev vis_reserve \
  --output "$root/field-compare-history.csv"
python scripts/score_evidence.py --matrix "$root/history" --cohorts vis_dev vis_reserve \
  --require-ctc --require-fields --arbitrate --grid \
  --methods grid_line grid_fields spanning_line spanning_fields --output "$root/vis-history.csv"
```

其中 `$oldargs` 应展开为九个由空格分开的参数。追加的 `vis_dev` 和 `vis_reserve` 是上次记录里单列的 90 行和 51 行。本轮也对这两批运行三款 VLM 及同一套字段复核。需要核对历史 `vis_check` 两个直接读法时，在导出历史比较之前先运行下文的 `spanning_line,spanning_fields`。

### 方格纸保护与标点对照

[方格纸保护](records/2026-12-27-grid-check.md)的 441 行使用固定清单。直接计算四个版本，按顺序校验是否与从未遮挡和已遮挡两份输出离线复放的文字相同。若有差异则以重新生成的结果为准。要在旧组上检查误伤，只需在完成两个预筛选版本及字段复核后使用相同计分命令，替换矩阵、组名和输出文件名。分数中的 `direct` 表明是否实际生成。另用[跨模型风险统计](records/2026-12-27-line-risk.md)核对共有改善与原本全对的损失。

```bash
python scripts/build_grid_check.py --test "$testfile"
grid_controls=span_fusion,cover_lines,evidence_lines,window_audit,center_audit,ruled_line,ruled_both
grid_methods=grid_line,grid_fields,spanning_line,spanning_fields
python scripts/run_matrix.py --dataset-config configs/datasets/grid_check.yaml \
  --output-root "$root/grid" --models "$models" --suites vis_grid,hwdb_grid \
  --methods "$grid_controls,$filters,$grid_methods"
python scripts/evidence_ctc.py --matrix "$root/grid" --suites vis_grid hwdb_grid
python scripts/review_line_fields.py --matrix "$root/grid" --suites vis_grid hwdb_grid
python scripts/review_line_fields.py --matrix "$root/grid" --suites vis_grid hwdb_grid --device cuda:0
python scripts/score_field_devices.py --matrix "$root/grid" --suites vis_grid hwdb_grid \
  --output "$root/field-compare-grid.csv"
python scripts/score_evidence.py --matrix "$root/grid" --cohorts grid_check \
  --require-ctc --require-fields --arbitrate --grid \
  --methods grid_line grid_fields spanning_line spanning_fields --output "$root/grid-results.csv"
python scripts/audit_grid_comparisons.py --matrix "$root/grid" --output "$root/grid-family.csv"
python scripts/score_line_risk.py --root "$root" --batch grid --output "$root/risk-grid.csv"
```

[48 个成组对照](records/2026-12-27-grid-family.md)只比较 441 行的直接生成。原图、旧方法、PP6 及两种格线检查均需完整。[原有 60 个符号检验](records/2026-12-27-line-risk.md)只问有多少组朝同一方向变化。新增的 48 个检验还保留每组节省的编辑数量。两者分别在各自的比较范围内校正，不能选取较小的数值代替另一项。

[再查 508 行](records/2026-12-27-cell-retest.md)使用同一批本地来源中的不同图，先生成 test、recheck、grid 三批配准记录。这次重建时还要核对排除过的邻图和对照图。运行时不加 `--init`。保留上一轮固定 `spanning_fields` 与去掉跨度的 `grid_fields` 两个版本的原始输出。

```bash
python scripts/build_cell_retest.py --test "$testfile"
python scripts/run_matrix.py --dataset-config configs/datasets/cell_retest.yaml \
  --output-root "$root/cells" --models "$models" --suites vis_cells,hwdb_cells \
  --methods cover_lines,grid_line,grid_fields,spanning_line,spanning_fields
python scripts/evidence_ctc.py --matrix "$root/cells" --suites vis_cells hwdb_cells
python scripts/score_cell_retest.py --matrix "$root/cells" --output "$root/cells.csv"
```

[最优连续子串](records/2026-12-27-best-substring.md)只作诊断，使用参考原文计算删首尾的误差下界。先完成四个目录的直接读法，保留上限失败，同时对三个模型共同未触顶的行另列结果。

```bash
python scripts/score_best_substring.py --root "$root" --batch center transfer recheck grid \
  --output "$root/best-substring.csv"
```

[逗号编码对照](records/2026-12-27-comma.md)另需首批、追加与固定后的 1,101 行历史对照。下列操作只对已完成的矩阵评分，省略 `--calibration` 时默认使用本轮 `runs/evidence/center`。

```bash
python scripts/review_ctc_stability.py --matrix "$root/transfer" --cohorts transfer hwdb_passage \
  --cache "$root/ctc-shifts" --device cpu --output "$root/stability-test.csv"
python scripts/score_comma_width.py --calibration "$root/history" --matrix "$root/transfer" \
  --cohorts transfer hwdb_passage --output "$root/comma-test.csv"
```

[调换争议字旁边的文字](records/2026-12-27-ctc-context.md)仅对已接受的单汉字修改做撤回检查。先做完对应矩阵下的直接生成。前三批读 `filtered_fields`，方格批读 `spanning_fields`。令 `--cached` 和生成观察值时的设备参数保持一致，即可仅复算全部配对指标。

```bash
python scripts/review_ctc_context.py --root "$root" --batch recheck --device cuda:0 \
  --output "$root/context-recheck.csv"
python scripts/review_ctc_context.py --root "$root" --batch transfer center grid --device cuda:0 \
  --output "$root/context-later.csv"
```

### 同一张图上的 PP6 对照

[匹配输入的比较](records/2026-12-27-grid-auxiliary.md)重新给 PP6 看原图和 `grid_line` 实际采用的图。其余条件不变，输入未改的行直接保留第一次读法。前两条只需要各批原图、矩阵清单与旧 PP6 对照。补全两种设备和各批已有的单行成绩后再运行最后一条，包括 `history` 的 GPU 字段检查、`transfer-fresh` 的直接生成及 `cells`。在前两条末尾加 `--cached` 可重查两种 RGB 输入、设备和识别器签名。主结果用 GPU 单条运行，CPU 单列。

```bash
python scripts/probe_grid_auxiliary.py --root "$root" --device cpu --output "$root/aux-grid-cpu"
python scripts/probe_grid_auxiliary.py --root "$root" --device cuda:0 --output "$root/aux-grid"
python scripts/score_grid_auxiliary.py --root "$root" --reads "$root/aux-grid" "$root/aux-grid-cpu" \
  --output "$root/auxiliary-control.csv"
```

在 `pp6_mask` 和 `vlm_mask` 两行，`before` 与 `after` 分别为原图和限制范围后的本项指标。比较两款识别器的 `additional_mask_gain` 先分别计算少了多少次编辑，再除以相同的参考字数，前列为 PP6，后列为原 VLM。其余列如 `joint_vs_pp6` 以名称后半为参照，`gain` 统一以正数代表改善。`drift` 只核对联合方法在相应图上记录了 PP6 读法的那些输入。全量分数包含没有复核记录的图片。

### 追加格线对照

[格线和笔画](records/2026-12-27-cross-grid.md)对四种事后调整使用相同的图片与独立 PP6 对照。先备齐上面各批单行与下文双行的清单。前两步分别固定纯像素决策、重读有分歧的图片，各自可加 `--cached` 验证。计分前须已完成上一节的 GPU 转录和双行 `grid_line`。最后一条只读指定图，默认主比较 `relative` 加字段复核。追加 `--single` 可只用 VLM，`--model pp6` 只用 PP6。

```bash
python scripts/probe_cross_grid.py --root "$root" --output "$root/cross-grid" --plan
python scripts/probe_cross_grid.py --root "$root" --output "$root/cross-grid" --observe
python scripts/score_cross_grid.py --root "$root" --output "$root/cross-grid-results.csv"
python scripts/probe_cross_grid.py --image data/benchmarks/evidence_lines/hwdb_00046.png --model paddle18
```

`masked` 和 `unmasked` 分别计新增与取消遮挡。一张图只要有一种规则的输入变化就重读两张图。所有规则均保留与原方法相同的输入所对应的旧结果。`saved` 相对已有输出，`paired_saved` 则在各自改动的图片上以同轮重读的原方法作参照。两者都以正数表示改善，双行的 `content_cer` 只计字母、数字、汉字等内容字符。

双行压力测试按原清单中的 `tier` 和 `meta.complete` 分开。检查两种输入逐图重读时，发现早期计分草稿会把合成组的五档合在一起。已在输出第一张比较表前修正，原先的判定、转录、分母和参考均未改动。只有 `full`、`full_pad` 和 `merged` 要求两行。其余三档要求中心一行，额外命中第二行的片段意味着串入。详见[原始清单](../configs/datasets/double_rows.lock.json)。

### 只检查外部补的纯白边

[补白对照](records/2026-12-27-white-padding.md)依赖上一节的像素清单、`cells` 与 `double` 的原读及 `grid_line`。前两条可加 `--cached`。最后一条为给定居中单行图的独立读法。默认删除对称纯白边后判定遮挡，`--keep-canvas` 在确定遮挡后再补回两侧白边。仅在已知有这种外部补白时使用。

```bash
python scripts/probe_white_padding.py --root "$root" --output "$root/white-padding" --plan
python scripts/probe_white_padding.py --root "$root" --output "$root/white-padding" --run
python scripts/probe_white_padding.py --image data/benchmarks/double_rows/crops/stress_0_three_quarters_pad.png --model paddle18
```

`margins.csv` 列出原始输入中两边同时有纯白行的图数。`scores.csv` 的主指标为 `score`，`delta` 和区间均为相对 `padded_grid` 的错误率变化，负数代表改善。AR 的方向与错误率相反。`net_edits_saved` 为节省的编辑次数。

## 从像素到状态

[换入残片后固定解码历史](records/2026-12-27-margin-continuation.md)单独读取人工参考，与自由解码的交换实验共享选图和端点。用 `--limit-pairs 1 --device cpu` 和单独输出目录可验证路径与重复输入，正式结果排除该选项。

[重复文本配对](records/2026-12-27-same-passage.md)先生成编号，再对照相同的四字集合。第二次调用要求四个 test 子集已完成基线、旧方法、预筛选及其联合复核。[跨轮查重](records/2026-12-27-line-reuse.md)去掉 `--scores` 可在模型生成前单独执行。图像配准另需带 SIFT 的 OpenCV，本地使用独立依赖目录。先配准再加入邻行文字。注册结果只进入测量脚本。自然图和人工干扰图的对照定义见[真实边缘](records/2026-12-27-natural-edges.md)、[起止与迁移](records/2026-12-27-transfer-plan.md)、[预填充缓存](records/2026-12-27-prompt-transfer.md)。

```bash
export PYTHONPATH="runs/tri_audit/registration_deps:runs/tri_audit/dataset_scores/deps:${PYTHONPATH:-}"
python scripts/register_line_overlap.py --source "$validation" --split validation --output "$root/alignment"
python scripts/register_line_overlap.py --source "$testfile" --split test --output "$root/alignment"
python scripts/register_line_overlap.py --source "$testfile" --split recheck --output "$root/alignment"
python scripts/register_line_overlap.py --source "$testfile" --split grid --output "$root/alignment"
python scripts/score_same_passage.py --source "$testfile" --root "$root" --plan "$root/repeated-pairs.json"
python scripts/score_same_passage.py --source "$testfile" --root "$root" --plan "$root/repeated-pairs.json" \
  --output "$root/same-passage.csv"
python scripts/score_line_reuse.py --validation "$validation" --test "$testfile" --root "$root" \
  --output "$root/line-reuse.csv" --scores "$root/line-reuse-scores.csv"
python scripts/score_line_overlap.py --source "$testfile" --split grid --alignment "$root/alignment" \
  --matrix "$root/grid" --output "$root/registered-grid.csv"
python scripts/score_ink_visibility.py --source "$testfile" --split test --alignment "$root/alignment" \
  --matrix "$root/transfer" --methods baseline line_prefilter filtered_fields --output "$root/visibility-test.csv"
python scripts/score_line_overlap.py --source "$testfile" --split recheck --alignment "$root/alignment" \
  --matrix "$root/recheck" --output "$root/registered-recheck.csv"
python scripts/score_line_overlap.py --source "$testfile" --split test --alignment "$root/alignment" \
  --matrix "$root/transfer" --output "$root/registered-test.csv"
python scripts/probe_rule_layout.py --font /mnt/c/Windows/Fonts/simkai.ttf --output "$root/layout-cpu" --device cpu
python scripts/probe_margin_exchange.py --source "$testfile" --alignment "$root/alignment" \
  --output "$root/exchange"
python scripts/probe_pixel_support.py --source "$testfile" --alignment "$root/alignment" \
  --reference "$root/exchange" --output "$root/pixel-support"
python scripts/probe_local_sites.py --source "$testfile" --alignment "$root/alignment" \
  --reference "$root/exchange" --batch "$root/pixel-support" --output "$root/local-sites"
python scripts/replay_margin_exchange.py --source "$testfile" --alignment "$root/alignment" \
  --reference "$root/exchange" --batch "$root/pixel-support" --single "$root/local-sites" \
  --output "$root/replay-exchange"
python scripts/score_line_anchors.py --split validation --source "$validation" --output "$root/anchors-validation.csv"
python scripts/score_line_anchors.py --split test --source "$testfile" --output "$root/anchors-test.csv"
python scripts/score_line_anchors.py --split recheck --source "$testfile" --output "$root/anchors-recheck.csv"
python scripts/score_line_anchors.py --split grid --source "$testfile" --output "$root/anchors-grid.csv"
python scripts/probe_mixed_margins.py --source "$testfile" --alignment "$root/alignment" \
  --exchange "$root/exchange" --output "$root/mixed-margins"
python scripts/probe_margin_continuation.py --source "$testfile" --alignment "$root/alignment" \
  --output "$root/margin-continuation"
python scripts/score_exchange_directions.py --source "$testfile" --root "$root/exchange" \
  --alignment "$root/alignment" --output "$root/exchange-directions.csv"
python scripts/score_match_specificity.py --split validation --source "$validation" --output "$root/specificity-validation.csv"
python scripts/score_match_specificity.py --split test --source "$testfile" --output "$root/specificity-test.csv"
python scripts/score_match_specificity.py --split recheck --source "$testfile" --output "$root/specificity-recheck.csv"
python scripts/score_match_specificity.py --split grid --source "$testfile" --output "$root/specificity-grid.csv"
python scripts/probe_prefix_collision.py --root "$root" --device cpu --output "$root/prefix-cpu"
python scripts/probe_natural_edges.py --alignment "$root/alignment" --output "$root/natural-edges"
python scripts/probe_line_position.py --device cpu --output "$root/position-v2"
python scripts/probe_line_position.py --device cpu --transfer --output "$root/position-transfer"
python scripts/probe_ocr_stops.py --device cpu --output "$root/stops-cpu"
python scripts/probe_ocr_stops.py --validation --single-controls --output "$root/stops-held"
python scripts/probe_stop_routes.py --validation --source "$root/stops-held" --output "$root/routes-held"
python scripts/probe_prompt_transfer.py --development "$root/stops-cpu" --validation "$root/stops-held" \
  --output "$root/prompt-transfer"
```

[视觉位置的像素核验](records/2026-12-27-pixel-support.md)复用完整交换记录。输入视觉网格改变时重新用模型的预处理器校准行列顺序。单独加 `--cached` 可核验旧输入并重算配对表。只有新实验中实际生成的两端点和混合读法参与该表，旧轨迹用来核对配对和解码漂移。

[更严格的片段归属核验](records/2026-12-27-match-specificity.md)在原配准和整边交换后执行。增加保留分隔符、与正文片段不重叠及更长匹配的条件。单行矩阵还没有完成两项一次生成版本时可以加 `--early`，最终对照不加。

[格线干预](records/2026-12-27-rule-layout.md)需要复核组与本机楷体文件。[交换手写残片](records/2026-12-27-margin-exchange.md)依赖 test 和 recheck 两份配准。[首 ID 冲突](records/2026-12-27-prefix-collision.md)用已有分组，固定指定的回答起点。两项仅用于干预研究。

[编号干预](records/2026-12-27-line-identifiers.md)不需要知道任何目标 token。行号由实验任意赋值。原应用的图没有这些编号。一次原生扫描和强制一个不同 token 的回答分支分开评估。

```bash
python scripts/probe_line_identifiers.py --group validation --output "$root/tag-held"
python scripts/probe_line_identifiers.py --group transfer --output "$root/tag-transfer"
python scripts/score_identifier_formats.py --group transfer --root "$root/tag-transfer" \
  --output "$root/tag-transfer-format.csv"
python scripts/build_double_rows.py --source "$testfile" --alignment "$root/alignment"
python scripts/probe_paired_identifiers.py --output "$root/tag-pairs"
python scripts/score_identifier_formats.py --group registered --root "$root/tag-pairs" \
  --output "$root/tag-pairs-format.csv"
```

[将首步和停笔用于真实历史](records/2026-12-27-boundary-policy.md)时按已有配准取两边都有邻行的图，对每种策略自由生成。原生结束符之外的换行截取只给简单对照使用。可加 `--cached` 检查日志再评分，`--limit 1` 只供单独目录的小样检查。用 CPU 试跑时加 `--device cpu`。

```bash
python scripts/probe_boundary_policy.py --alignment "$root/alignment" \
  --validation "$validation" --test "$testfile" --output "$root/decisions"
```

[逐图核对首步和停笔](records/2026-12-27-boundary-policy.md)需要保留上一条命令的原始轨迹、配准和裁图。在浏览器中打开 `runs/evidence/boundary-cases.html` 即可比较 168 张图。上下虚线标示估计边界。以编辑距离核对原图、两种单独干预、联合干预、全程遮挡、前三步和两个方向。关闭对齐可以看原始输出。所有条件逐项核对总编辑数、全对数、触顶数与变好变差的行数。该页含参考和预测全文，通过相对路径引用本机图像，只留在忽略的本地目录。

```bash
python scripts/explore_boundaries.py --root "$root" --output "$root/boundary-cases.html"
```

[核对批量与逐图生成](records/2026-12-27-endpoint-audit.md)需要完整的 `center` 和 `transfer` 原读与 `center_audit`。核对时沿用上面传入的相对路径。

```bash
python scripts/audit_boundary_decoding.py --root "$root" --decisions "$root/decisions" \
  --output "$root/decoding-audit.csv"
```

[事后检查编码差异](records/2026-12-27-boundary-content.md)时加 `--content`。保留两份结果。

```bash
python scripts/audit_boundary_decoding.py --root "$root" --decisions "$root/decisions" \
  --content --output "$root/boundary-content.csv"
```

[终点长度的强对照](records/2026-12-28-stopping-lengths.md)不新增模型生成。第一条核对本地分词器、同一套停止轨迹和遮挡图完整读法。第二条对照主图和遮挡图各自写出的 ID 序列，按两个回答中较短的长度内是否已有不同的 ID 分层，再复核两种方法的停止位置和编辑数。两种分层均由模型输出决定。

```bash
python scripts/audit_stopping_lengths.py --root "$root" --output "$root/stopping-lengths"
python scripts/audit_stopping_prefixes.py --root "$root" --output "$root/stopping-prefixes.csv"
```

[交换视觉改动的位置](records/2026-12-27-edge-location.md)依赖 `natural-edges` 的 168 张图和逐项日志。沿用那次运行的设备名及模型路径。每个模型每张图做上下取值、上下放置、反向与通道对照。固定参考前缀，仅用于诊断，不能作为未知文本的修复方法。

```bash
python scripts/probe_edge_location.py --alignment "$root/alignment" --reference "$root/natural-edges" \
  --output "$root/edge-location"
```

### 把固定宽度迁回中文行

[固定带对照](records/2026-12-27-fixed-band.md)在 `cross-grid`、`cells` 和 `history/vis_check` 完成后运行。原 mini 的 90 行取自锁定清单。保留 `--run` 并加 `--cached` 可只核验和重算统计。

```bash
python scripts/probe_fixed_band.py --root "$root" --output "$root/fixed-band" --plan
python scripts/probe_fixed_band.py --root "$root" --output "$root/fixed-band" --run
```

### 两行都在时能否选择其中一行

[换提示词](records/2026-12-27-requested-line.md)和[模型原有的区域接口](records/2026-12-27-native-region.md)共享输入、设备和对照。每批先运行提示，再执行依赖提示输出的两项。重复第二批时三个脚本一起加 `--transfer`，同时更换输入与输出目录。状态交换使用相同编号的规格，首批与第二批分别计算。

```bash
python scripts/probe_requested_line.py --output "$root/requests-held"
python scripts/probe_region_requests.py --requests "$root/requests-held" --output "$root/region-held"
python scripts/probe_free_routes.py --requests "$root/requests-held" --output "$root/free-held"
python scripts/probe_row_identity.py --device cpu --output "$root/identity-cpu"
python scripts/probe_row_identity.py --device cpu --transfer --output "$root/identity-transfer-cpu"
python scripts/probe_hybrid_state.py --alignment "$root/alignment" --reference "$root/natural-edges" \
  --output "$root/hybrid"
python scripts/score_region_lines.py --matrix "$root/transfer" --suites hwdb_test8 hwdb_passage vis_transfer \
  --output "$root/region-lines-test"
python scripts/probe_marked_boundaries.py --batch transfer --matrix "$root/transfer" \
  --output "$root/markers-test"
```

核对[两端闭合的真实内容](records/2026-12-27-marker-closure.md)另需以下两批与已有的三份手写邻行配准。`effects.csv` 里的 `marker_closed` 与 `marker_caps` 都是强制双端条件的统计。各画布的闭合与截断次数分别在 `marker-closure.csv` 的 `closed` 与 `truncated`。追加对照的差值和区间统一按 CER 表达，负值表示减少错误。

```bash
python scripts/probe_marked_boundaries.py --batch center --matrix "$root/center" --output "$root/markers-val"
python scripts/probe_marked_boundaries.py --batch recheck --matrix "$root/recheck" --output "$root/markers-recheck"
python scripts/audit_marker_closure.py --root "$root" --validation "$validation" --test "$testfile" --output "$root/marker-closure.csv"
```

[选框与格式的拆分](records/2026-12-27-region-diagnosis.md)还使用复核批。先运行上面的迁移批，再补跑以下命令。核查脚本读取两批原读、区域接口输出及校验清单。只在两款 Paddle 的预测框中计算知晓答案时改变竖直区间的上界，且保持每个片段内部及片段间的原始顺序。

```bash
python scripts/score_region_lines.py --matrix "$root/center" --suites hwdb_followup vis_followup --output "$root/region-lines-val"
python scripts/audit_region_lines.py --root "$root" --output "$root/region-diagnosis.csv"
```

历史 VisCGEC 的两个清单没有逐图像素摘要。先运行上文的 `cross-grid`。以下两条区域推理命令按清单摘要、索引、编号和图片路径复用其已记录的 RGB 摘要。即使在缓存模式下，也会逐图核对像素。

对[水平方向重合的框](records/2026-12-27-spot-overlap.md)，先读取同为 90 行的开发批和另一批 130 行。前者目录名沿用初始设置，分数标为 `dev`。原 mini 只取后者中与 375 项锁定清单匹配的 90 行。只有两款 Paddle 会输出这些定位框。默认按纵向中心优先去掉同列重复，失败才读原图。`--copy-width` 额外读取原图以核对标点宽度。单图调用不使用定位缓存、文件名或标签。分数变化以垂直区间固定时的读法为参照，`saved` 为正代表改善。整框选择下界只保留原有 `region` 读法的回退，其他方法若另行回到普通 OCR 可以超出这个界。

```bash
python scripts/score_region_lines.py --matrix "$root/history" --suites vis_dev --output "$root/region-lines-mini"
python scripts/score_region_lines.py --matrix "$root/history" --suites vis_check --output "$root/region-lines-check"
python scripts/probe_spot_overlap.py --root "$root" --output "$root/spot-overlap.csv"
python scripts/probe_spot_overlap.py --image data/benchmarks/evidence_lines/casia_val_00379.png --model paddle18
python scripts/probe_spot_overlap.py --image data/benchmarks/evidence_lines/casia_val_00379.png --model paddle16 --copy-width
```

在 [交换残片](records/2026-12-27-margin-exchange.md)的 `effects.csv` 和校验清单齐全后，可以查看两种方向的每张图、三个模型的真实输出和命中的文字片段。输出需要保留 `views` 子目录，仅在本地使用。原始手写片段和识别文字都不进入汇总结果页。

```bash
python scripts/inspect_margin_exchange.py --source "$testfile" --root "$root/exchange" \
  --alignment "$root/alignment" --output "$root/inspect"
```

完整双行和[表单裁图](records/2026-12-27-form-margins.md)另算误删。双行需先运行上面的 `build_double_rows.py`。

```bash
python scripts/run_matrix.py --dataset-config configs/datasets/double_rows.yaml \
  --output-root "$root/double" --models "$models" --suites double_synthetic,double_merged \
  --methods center_audit,window_audit,center_prompt,clipped_line,grid_line
python scripts/score_border_ink.py --matrix "$root/double" --suites double_synthetic double_merged \
  --output "$root/border-double.csv"
python scripts/build_form_margins.py
python scripts/run_matrix.py --dataset-config configs/datasets/form_margins.yaml \
  --output-root "$root/forms" --models "$models" --suites form_lines \
  --methods center_audit,window_audit,center_prompt
python scripts/run_matrix.py --dataset-config configs/datasets/form_margins.yaml \
  --output-root "$root/forms" --models "$models" --suites form_controls --methods baseline
python scripts/score_form_margins.py --matrix "$root/forms" --output "$root/forms-all.csv"
```

## 指定词框、普通拼写与上下文

原始 CHAOS-Bench 和 FUNSD 本地归档在[抽样约定](records/2026-12-27-words.md)中区分。新普通词来自训练页，仅推理。原方法直接重放六图组批的预测。后续方法去掉外侧空白控制图后重新生成，检查批量变化。下面的 `read` 和 `explain` 分文件存储，后者使用已知参考做诊断。

```bash
python scripts/build_funsd_pairs.py --zip runs/tri_audit/funsd.zip
python scripts/build_word_regions.py
python scripts/build_word_controls.py
python scripts/probe_word_regions.py --output "$root/words" \
  --suites development matched_development regression repeat matched_repeat ordinary
python scripts/score_word_regions.py --root "$root/words" --output "$root/word-results-test" \
  --suites regression repeat matched_repeat ordinary
python scripts/score_word_pairs.py --root "$root/words" --output "$root/word-results-test" \
  --suites matched_repeat
python scripts/score_word_vote.py --root "$root/words" --output "$root/vote-test.csv" \
  --suites regression repeat matched_repeat ordinary
python scripts/probe_word_spacing.py --output "$root/spacing"
python scripts/probe_word_cuts.py --output "$root/word-cuts"
python scripts/probe_future_context.py --chinese /mnt/c/Windows/Fonts/simsun.ttc --output "$root/future"
python scripts/score_future_context.py --root "$root/future"
python scripts/audit_future_controls.py --root "$root/future" --output "$root/future-controls.csv"
python scripts/probe_word_controls.py --previous "$root/words" --output "$root/word-control"
python scripts/score_word_length.py --root "$root/word-control" --output "$root/word-length.csv"
python scripts/score_word_support.py --root "$root/word-control" --output "$root/word-support.csv"
python scripts/probe_word_literal.py --root "$root/word-control" --output "$root/word-once"
python scripts/export_evidence.py --kind words --input "$root/word-control/effects.csv" \
  "$root/word-length.csv" "$root/word-support.csv" "$root/word-once/effects.csv" \
  --output "$root/word-totals.csv"
```

实际应用只需给定自己的裁图、冻结上下文和识别预算。已有 [line_context](../src/ocr_mech/adapters/context_lines.py) 可复用。[word_repair.transcribe](../src/ocr_mech/interventions/word_repair.py) 只适用于已经定位的单词，返回值按该协议去除空白。遇到多词输入不可这样处理。给定多行及其中心时，[identifier_parser.scan](../src/ocr_mech/interventions/identifier_parser.py) 返回原始整图转录、按编号的分行结果与截断状态。若没有正确读到编号，可能返回空行。不能将这些空行从分母删除。

[在真实词框复核分段编码](records/2026-12-27-aligned-words.md)只使用原读和五图中间插空提出候选。对照同一框的删目标和删远端读法，不载入第二个读者。需要 `word-control` 的分模型记录及其 `inputs.json`。

```bash
python scripts/probe_aligned_words.py --root "$root/word-control" --output "$root/aligned-words"
```

### 保留空格时的 FUNSD 对照

词框实验中的 `ordinary` 和旧 `funsd_pairs` 共享 100 个词。下列脚本要求两个存储路径的实际像素相同，逐例核对 48 与 512 上限的原读 token 和字符串。分开报告原输出、去空白、去格式和实际复核。这里精确匹配要求与完整人工文字相同，不给原读去空格。普通词框协议另有去空格的原读，不能把它当成另一份样本。

```bash
python scripts/run_matrix.py --dataset-config configs/datasets/public_eval.yaml \
  --output-root "$root/short" --models "$models" --suites funsd_pairs --methods document_extent
python scripts/score_evidence.py --matrix "$root/short" --cohorts funsd_pairs \
  --methods document_evidence document_extent --output "$root/funsd.csv"
python scripts/score_short_words.py --matrix "$root/short" --words "$root/word-control" \
  --output "$root/short-words.csv"
```

### 中文原字和空隙

[分歧复核](records/2026-12-27-han-evidence.md)与[空隙对照](records/2026-12-27-han-gaps.md)需要完成对应批次的单行矩阵、独立 PP6 及字段复核。下面只取迁移轮。若要同时执行复核轮，给三个脚本的 `--groups` 一起加上 `followup`，并按 [probe_han_evidence.py](../scripts/probe_han_evidence.py) 的 `SETS` 准备完整历史套件。不同设备或批次应分目录，评分加载推理实际使用的设备配置。

```bash
python scripts/probe_han_evidence.py --root "$root" --groups transfer --output "$root/han-transfer"
python scripts/score_han_evidence.py --root "$root" --groups transfer --traces "$root/han-transfer" \
  --output "$root/han-transfer.csv"
python scripts/probe_han_gaps.py --root "$root" --groups transfer --traces "$root/han-transfer" \
  --output "$root/gap-transfer"
```

上例只对迁移集复验。对照主报告的历史 CPU 和其他成组实验，按以下目录分别保留。分组内部按来源计算，不能把 VisCGEC 与 CASIA 的编辑数放在同一分母。若改在 GPU 上重跑开发集，在首三条用 `han-dev-gpu` 和 `gap-dev-gpu` 作独立目录及文件名，去掉 `--device cpu`。

```bash
python scripts/probe_han_evidence.py --groups development --device cpu --output "$root/han-dev"
python scripts/score_han_evidence.py --groups development --traces "$root/han-dev" --output "$root/han-dev.csv"
python scripts/probe_han_gaps.py --groups development --device cpu --traces "$root/han-dev" --output "$root/gap-dev"
python scripts/probe_han_evidence.py --groups followup transfer --output "$root/han-val"
python scripts/score_han_evidence.py --groups followup transfer --traces "$root/han-val" --output "$root/han-val.csv"
python scripts/probe_han_gaps.py --groups followup transfer --traces "$root/han-val" --output "$root/gap-val"
python scripts/probe_han_evidence.py --groups recheck older --output "$root/han-more"
python scripts/score_han_evidence.py --groups recheck older --traces "$root/han-more" --output "$root/han-more.csv"
python scripts/probe_han_gaps.py --groups recheck older --traces "$root/han-more" --output "$root/gap-more"
```

[原双渲染打分复核](records/2026-12-27-evidence.md#去掉两张渲染图后原来的收益还在吗)需要本地归档的 1.8 候选 `dual_ab_{vis_dev,dev726,fresh375}.jsonl` 和生成它们时的原读。先将 ID、清单、分组、原读和字数逐项对齐，再复算所有候选的得分成分与编辑数。校验只使用文件中实际存下来的量，错位两图只存了相对强者的落差。这一步不重新生成候选。原始候选含文本，随本地实验保存。

```bash
python scripts/audit_local_agreement.py --archive runs/single_vlm_probes \
  --matrix runs/tri_audit/matrix --output "$root/local-archive.csv"
```

[单模型备选字和局部校准](records/2026-12-27-glyph-calibration.md)只读按上面配置生成的单行原读、清单与本机楷体。用 `--device cpu --limit 2 --models paddle18` 和不同目录检查小样，`--limit` 按每个套件取前两行，只写 `pilot.csv`。正式结果为各自的 `scores.csv`，加 `--cached` 可检查像素和推理签名并重算。主版本 `calibrated_shift` 同时要求原位证据高于校准值、两张错位对照均较弱。原读和备选放进整句后分别找最少编辑再最少空缺的所有对齐。两者给出的目标字都唯一且一致时才归类为第一、第二或两者皆非。对不齐和多解单列。

```bash
python scripts/probe_local_line.py --groups recheck grid_check --output "$root/local-line-dev"
python scripts/probe_local_line.py --groups transfer hwdb_passage followup cells --output "$root/local-line-test"
python scripts/probe_local_agreement.py --groups lines_726 fresh375 --output "$root/local-agreement-dev"
python scripts/probe_local_agreement.py --groups vis_dev --output "$root/local-agreement-old"
python scripts/probe_local_agreement.py --groups recheck transfer hwdb_passage grid_check --output "$root/local-agreement-test"
python scripts/audit_localization.py --archive runs/single_vlm_probes --dev "$root/local-agreement-dev" \
  --old "$root/local-agreement-old" --output "$root/localization-drift.csv"
python scripts/probe_glyph_calibration.py --groups lines_726 recheck --output "$root/cal-dev"
python scripts/probe_glyph_calibration.py --groups transfer hwdb_passage grid_check --output "$root/cal-test"
```

[局部与其余位置的组合](records/2026-12-27-local-combinations.md)要求两批 `probe_local_line.py` 完整输出。按四个端点核对编辑数，逐模型报告修复的来源。另一次删除在任一端点触顶的行，三款模型共用分母。此步只重算已有记录。

```bash
python scripts/audit_local_combinations.py --root "$root" \
  --probes "$root/local-line-dev" "$root/local-line-test" --output "$root/local-combinations.csv"
```

[整行原位替换](records/2026-12-27-inplace.md)要求上一步的 `scores.inputs.json` 可用于逐项核验。来源设备与本次设备分开记录，默认都是 `cuda:0`。`scores.csv` 为整行得失和单字诊断，`scores-slots.csv` 按首选正确、备选正确、两者都错等列出不同响应。只做小样可用 `--groups recheck --limit 2 --device cpu` 配单独目录。

```bash
python scripts/probe_inplace_glyph.py --calibration "$root/cal-dev" --groups lines_726 recheck \
  --output "$root/inplace-dev"
python scripts/probe_inplace_glyph.py --calibration "$root/cal-test" --groups transfer hwdb_passage grid_check \
  --output "$root/inplace-test"
```

## 跨任务区域

见[文档约定](records/2026-12-27-document-protocol.md)、[范围检查](records/2026-12-27-document-extent.md)、[历史批](records/2026-12-27-archive.md)和 [CDM 的本地渲染约束](records/2026-12-27-cdm.md)。文档分数依赖固定上游版本及本机字体，参见[原生指标说明](records/2026-12-26-dataset-metrics.md)。CDM 单独执行，不解析或执行来源不明的 TeX 命令。全程按指定区域评分，不将结果写成官方整页总榜。

```bash
upstream=runs/tri_audit/dataset_scores
python scripts/run_matrix.py --dataset-config configs/datasets/public_eval.yaml \
  --output-root "$root/docs" --models "$models" \
  --suites public_dev,public_test,screen_check,screen_repeat,hme_dev,hme_check \
  --methods document_extent
python scripts/score_evidence.py --matrix "$root/docs" --upstream-root "$upstream" \
  --cohorts public_dev public_test screen_check screen_repeat hme_dev hme_check \
  --methods document_evidence document_extent --output "$root/docs-final.csv"
python scripts/run_matrix.py --output-root "$root/legacy" --models "$models" \
  --suites mini,real,virgin,virgin_v2 --methods document_extent
python scripts/score_evidence.py --matrix "$root/legacy" --upstream-root "$upstream" \
  --cohorts mini archive --methods document_evidence document_extent --output "$root/archive-final.csv"
```

`archive` 包含 `mini`。所有方法的预测文件必须齐全。额外回放 `document_guard` 和候选级消融使用 `document_evidence` 中记录的实际读法。在纯公式任务上可另跑 `formula_phase`，在印刷文字区域上另看 `paragraph_coverage`。在历史表格中旧控制的覆盖因模型而异。使用 `export_evidence.py --kind documents` 可保留实际观测。缺少旧控制的行不会以任一其他方法填充。

按 [CDM 本地渲染步骤](records/2026-12-27-cdm.md)准备好同一版本的工具和字体以后，实际比较还包括 `document_extent` 和 `grid_medoid`。下面只在有数字或照片公式的组运行，历史组合在 `archive` 中计一次。最后一条在下文 `natural_blocks` 全部生成后运行。

```bash
python scripts/score_formula_cdm.py --matrix "$root/docs" --suites public_dev public_test screen_check \
  --root "$root/cdm" --upstream "$upstream" --workers 3 --extent \
  --font /mnt/c/Windows/Fonts/simkai.ttf --output "$root/cdm-docs-complete.csv"
python scripts/score_formula_cdm.py --matrix "$root/legacy" --suites archive \
  --root "$root/cdm" --upstream "$upstream" --workers 3 --extent \
  --font /mnt/c/Windows/Fonts/simkai.ttf --output "$root/cdm-archive-complete.csv"
python scripts/score_formula_cdm.py --matrix "$root/blocks" --suites natural_blocks \
  --root "$root/cdm" --upstream "$upstream" --workers 3 --extent \
  --font /mnt/c/Windows/Fonts/simkai.ttf --output "$root/cdm-blocks.csv"
```

对[配对段落](records/2026-12-27-paragraph-edge.md)先一次生成所有候选，再离线评分。已有完整参考表时加 `--appendix` 可以只导出追加比较。与 `score_evidence.py` 合并前按行键排查重复。

```bash
python scripts/build_text_coverage.py
python scripts/run_matrix.py --dataset-config configs/datasets/text_coverage.yaml \
  --output-root "$root/paired" --models "$models" --suites paired_text \
  --methods document_extent,paragraph_coverage,printed_agreement
python scripts/score_paragraph_edge.py --matrix "$root/paired" --cohorts paired_text \
  --upstream-root "$upstream" --require-paragraph --output "$root/edge-paired-with-references.csv"
```

### 区分候选不足和读法选择

[多网格比较](records/2026-12-27-grid-choice.md)要求原读、`document_evidence`、`document_extent` 三份完整日志。前三种网格的实际提议可能为空，不能把事后找到的最佳候选作为推理输出。下列文件中 `uses_reference=1` 的三种方法为逐页最优选择上限，只做诊断。`scored` 是能做完整路径比较的个数，`has_second`、`has_third` 只计存下的候选，均以完整分母计最终指标。

```bash
python scripts/score_grid_choice.py --matrix "$root/docs" --upstream-root "$upstream" \
  --cohorts public_dev public_test screen_check screen_repeat hme_dev hme_check \
  --output "$root/choice-docs.csv"
python scripts/score_grid_choice.py --matrix "$root/legacy" --upstream-root "$upstream" \
  --cohorts mini archive --output "$root/choice-archive.csv"
```

[漏行检查](records/2026-12-27-paragraph-prefix.md)另需先完成下文的 `paragraph_coverage`。用同一次完整放大图解码做简化比较。输入矩阵和批次可以换成 `legacy` 的 `mini archive`、`paired` 的 `paired_text` 或 `stress` 的 `natural_text small_text`。这两批新增的长段落也可比较上面的多网格选择，另有 `blocks` 的 `natural_blocks` 可做公式和表格选择比较。

```bash
python scripts/score_paragraph_prefix.py --matrix "$root/docs" --upstream-root "$upstream" \
  --cohorts public_dev public_test screen_check screen_repeat --output "$root/recovery-docs.csv"
```

[按行重读](records/2026-12-27-paragraph-rows.md)也以同一份原读和已完成的 `paragraph_coverage` 为对照。各命令需要在对应矩阵的候选生成完成后运行。脚本只为触发的图加载原模型。为便于比较，会额外生成所有单行和完整放大读法。再次复算可加 `--cached` 禁止新解码。表中 `retries` 为实际应用所需的额外生成数，`audit_reads` 包括实验对照。两者都计入被拒绝的候选。`capped_retained` 是仍然照录原触顶字符串的数量，单纯截短这种字符串也会使该值减少。

```bash
python scripts/probe_paragraph_rows.py --matrix "$root/docs" --upstream-root "$upstream" \
  --cohorts public_dev public_test screen_check screen_repeat --output "$root/rows-docs.csv"
python scripts/probe_paragraph_rows.py --matrix "$root/legacy" --upstream-root "$upstream" \
  --cohorts mini archive --output "$root/rows-legacy.csv"
python scripts/probe_paragraph_rows.py --matrix "$root/paired" --upstream-root "$upstream" \
  --cohorts paired_text --output "$root/rows-paired.csv"
python scripts/probe_paragraph_rows.py --matrix "$root/stress" --upstream-root "$upstream" \
  --cohorts natural_text small_text --output "$root/rows-stress.csv"
```

[完整区块的独立拼写核对](records/2026-12-27-block-check.md)在对应矩阵 `document_extent`、`paragraph_coverage`、`printed_agreement` 都完成后运行。逐行观测按图像与解码设置复用，异常区块此前未运行过这项检查，脚本会补齐。只做重算时也能加 `--cached`。对比每种局部读取时使用相同的全部提议。组合的实际路线由整块选择决定。

```bash
python scripts/probe_block_check.py --matrix "$root/docs" --upstream-root "$upstream" \
  --cohorts public_dev public_test screen_check screen_repeat --output "$root/block-check-docs.csv"
python scripts/probe_block_check.py --matrix "$root/paired" --upstream-root "$upstream" \
  --cohorts paired_text --output "$root/block-check-paired.csv"
python scripts/probe_block_check.py --matrix "$root/stress" --upstream-root "$upstream" \
  --cohorts natural_text small_text --output "$root/block-check-stress.csv"
python scripts/probe_block_check.py --matrix "$root/legacy" --upstream-root "$upstream" \
  --cohorts mini archive --output "$root/block-check-legacy.csv"
```

### 核对旧方法

[新旧配对原则](records/2026-12-27-previous.md)要求两款 Paddle 在同一原读上执行旧的多任务方法 `document_fusion`。Ovis 保留原先的单行旧方法对照。先运行以下两条矩阵命令，再导出包含旧方法列的表。第三条命令仅用来核对昨日文档表，需要[原始历史文本缓存](records/2026-12-26-dataset-metrics.md)，不影响直接推理和评分。

```bash
python scripts/run_matrix.py --output-root "$root/legacy" --models paddle18,paddle16 \
  --suites mini,real,virgin,virgin_v2 --methods document_fusion,cover_lines
python scripts/run_matrix.py --dataset-config configs/datasets/public_eval.yaml \
  --output-root "$root/docs" --models paddle18,paddle16 \
  --suites public_dev,public_test,screen_check,screen_repeat,hme_dev,hme_check \
  --methods document_fusion
python scripts/verify_previous_fusion.py --matrix "$root/legacy" --upstream-root "$upstream" \
  --output "$root/previous-fusion.csv"
```

另用[上一轮的逐数据集清单](records/2026-12-26-dataset-scores.csv)检查同分母复现。完成上面的历史行、补充行、历史区域、公开文档与手写公式后执行。这里的 135 行覆盖主协议、全分组中的原读与三种旧对照，部分是同一批的派生对照或子集合并。脚本检查分母、完整任务标识、主分数和次分数，保留差异字段。单项得分相同不代表逐字转录相同。

```bash
python scripts/verify_miniset_history.py --root "$root" --upstream-root "$upstream" \
  --output "$root/miniset-history.csv"
```

### 在同一份原始清单上执行固定复核

按顺序补足历史单行与正文读法，再逐数据集按原指标归并。下例使用已经完成 `document_extent` 的同一矩阵。旧行与单独的 `vis_check` 必须一一对应。所有对照都实际读取这些区域。使用 `--appendix` 可只导出附加比较。

```bash
python scripts/run_matrix.py --dataset-config configs/datasets/public_eval.yaml \
  --output-root "$root/history" --models "$models" --suites vis_check \
  --methods spanning_line,spanning_fields
python scripts/run_matrix.py --dataset-config configs/datasets/public_eval.yaml \
  --output-root "$root/history" --models "$models" --suites vis_check \
  --methods grid_line,grid_fields
python scripts/run_matrix.py --output-root "$root/legacy" --models "$models" \
  --suites mini,real,virgin,virgin_v2 --methods paragraph_coverage,printed_agreement
python scripts/score_scope_review.py --matrix "$root/legacy" --lines "$root/history" \
  --upstream-root "$upstream" --cohorts mini archive --compare-previous --output "$root/review-history.csv"
python scripts/run_matrix.py --dataset-config configs/datasets/public_eval.yaml \
  --output-root "$root/docs" --models "$models" \
  --suites public_dev,public_test,screen_check,screen_repeat \
  --methods paragraph_coverage,printed_agreement
python scripts/score_scope_review.py --matrix "$root/docs" --upstream-root "$upstream" \
  --cohorts public_dev public_test screen_check screen_repeat hme_dev hme_check hme_all \
  --compare-previous --output "$root/review-docs.csv"
```

`review` 对公式、表格重放相应的保护判断，对正文块分别比较补行、删除裁边误读、同位字母替换。正文和居中一行的联合分支可能调用 PP6。比较加入核对之后的方法与只用 VLM 的消融时，应注明这笔额外计算。[单词复核](records/2026-12-27-word-length.md)的对应结果在 `word-length.csv`，不能归入整块的命中数。

### 旧英文区块、公式和缩小的正文

词框已知的读法和[从整块主动寻找词](records/2026-12-27-printed-blocks.md)使用不同的分母。后者先从图上定位可能的字词，再由各 VLM 检查分歧。保留目标区域以外的改动，不能用一项命中率推算整篇的正确率。每条命令都需要相同的设备参数。表格仅对分辨率分支复放[重排拒绝](records/2026-12-27-reflow.md)。

```bash
python scripts/probe_printed_blocks.py --root "$root/printed" --matrix "$root/legacy" \
  --suites mini virgin virgin_v2 --stage detect
python scripts/probe_printed_blocks.py --root "$root/printed" --matrix "$root/legacy" \
  --suites mini virgin virgin_v2 --stage verify
python scripts/probe_printed_blocks.py --root "$root/printed" --matrix "$root/legacy" \
  --suites mini virgin virgin_v2 --stage score --upstream-root "$upstream" --output "$root/printed-results.csv"
python scripts/verify_printed_agreement.py --matrix "$root/legacy" --root "$root/printed" \
  --output "$root/printed-agreement-audit.csv"
python scripts/score_table_reflow.py --matrix "$root/legacy" --suites mini real virgin virgin_v2 \
  --archive --upstream-root "$upstream" --output "$root/reflow-archive-complete.csv"
python scripts/run_matrix.py --dataset-config configs/datasets/public_eval.yaml --models "$models" \
  --output-root "$root/phase" --suites hme_dev,hme_check --methods formula_phase
python scripts/score_evidence.py --matrix "$root/phase" --cohorts hme_dev hme_check \
  --methods formula_phase --output "$root/phase-scores-v2.csv"
python scripts/audit_formula_phase.py --phase "$root/phase" --reference "$root/docs" \
  --output "$root/formula-view-errors.csv"
python scripts/build_document_extent.py --include-structures
python scripts/run_matrix.py --dataset-config configs/datasets/evidence_docs.yaml --models "$models" \
  --output-root "$root/stress" --suites natural_text,small_text \
  --methods document_extent,paragraph_coverage,printed_agreement
python scripts/score_evidence.py --matrix "$root/stress" --upstream-root "$upstream" \
  --cohorts natural_text small_text natural_reduced small_reduced --output "$root/stress-all.csv"
python scripts/run_matrix.py --dataset-config configs/datasets/evidence_docs.yaml --models "$models" \
  --output-root "$root/blocks" --suites natural_blocks --methods document_extent
python scripts/score_evidence.py --matrix "$root/blocks" --cohorts natural_blocks \
  --upstream-root "$upstream" --output "$root/blocks-all.csv"
```

手写公式以 `hit_rate` 为主。补充的 `body_exact` 在统一的公式分词和去编号后检查一致，`unwrapped_exact` 只去空白和最外层数学分隔符，`raw_exact` 逐字符比较。早期平移视图评分把第二种写到了第一种的同名列，请用本版脚本直接从预测重算。保留旧输出并使用上述 `-v2` 文件名，避免混用。

以上 `natural_blocks` 只取本地 `natural_dev` 中原分辨率的 26 个表格和 18 个公式。缩小实验只作用于正文。`natural_reduced` 与 `small_reduced` 排除原尺寸已经很小、实际上没有缩放的样本。数字版与屏摄版按域计分。

## 按原小集核对方法改动

[逐组对照脚本](../scripts/summarize_minisets.py)只接收完整配对，保留各任务的计分方向。输入使用 `score_scope_review.py` 的完整导出。对 `mini`、`archive`、公开区域、两组屏摄及手写公式，须按上面命令在两款 Paddle 上实跑旧方法。新版表格同时相对旧方法及它的标题保护版本计分。Ovis 没有对应的旧区域方法，相关字段留空。手写单行部分的上版方法为 `cover_lines`。模型选择仅决定哪些旧分数有可用的对照。

```bash
python scripts/score_evidence.py --matrix "$root/center" --cohorts followup \
  --require-ctc --require-fields --arbitrate --grid \
  --methods grid_line grid_fields spanning_line spanning_fields --output "$root/val-all.csv"
python scripts/score_evidence.py --matrix "$root/transfer" --cohorts transfer hwdb_passage \
  --require-ctc --require-fields --arbitrate --grid \
  --methods grid_line grid_fields spanning_line spanning_fields --output "$root/transfer-all-v2.csv"
python scripts/score_evidence.py --matrix "$root/recheck" --cohorts recheck \
  --require-ctc --require-fields --arbitrate --grid \
  --methods grid_line grid_fields spanning_line spanning_fields --output "$root/recheck-all.csv"
python scripts/score_scope_review.py --matrix "$root/paired" --upstream-root "$upstream" \
  --cohorts paired_text --output "$root/review-paired.csv"
python scripts/score_scope_review.py --matrix "$root/blocks" --upstream-root "$upstream" \
  --cohorts natural_blocks --output "$root/review-blocks.csv"
python scripts/score_scope_review.py --matrix "$root/stress" --upstream-root "$upstream" \
  --cohorts natural_text small_text --output "$root/review-stress.csv"
python scripts/summarize_minisets.py --input "$root/historical-all.csv" "$root/vis-history.csv" \
  "$root/val-all.csv" \
  "$root/transfer-all-v2.csv" "$root/recheck-all.csv" "$root/grid-results.csv" \
  "$root/review-history.csv" "$root/review-docs.csv" "$root/review-paired.csv" \
  "$root/review-blocks.csv" "$root/review-stress.csv" --output "$root/minisets.csv"
```

`baseline`、`previous` 和 `score` 依次为原读、上版和本轮固定读法。无前缀的差值、区间、改好和改坏数相对原读，`vs_previous_` 相对上版。其余 `whole`、`pp6`、`single` 和 `frame` 分别为整行二选一、单用 PP6、单模型跨度检查和原表格标题保护。差值均为新减旧。所有分数保留 0 到 1 的计量单位，错误率可超过 1。分组及分母只在同一行内比较。指定词框另见 `word-totals.csv`。分批生成时可以用 `--subset`，仍会要求该批的三个模型、全部输入和主对照。

将 `minisets.csv` 和 `words.csv` 存在同一目录后，可用下列命令生成按来源和输入任务拆开的 Markdown 分数表。完整性检查包括各批总分母、三款模型是否齐全、旧对照可用性和 PP6 是否一致。这里只输出固定方法。没有从每个格子挑选最高分。

```bash
python -m ocr_mech.report.miniset_table --scores "$root/minisets.csv" \
  --words docs/records/evidence/words.csv --output "$root/minisets.md"
```

### 修订版与固定版的逐项比较

须先完成上表、508 行复验、四份 `block-check-*.csv`、历史 `vis_check` 的两套读法和词框观察。`score_revisions.py` 从相同词框的原始记录重算两版的配对差。只在 PP6 提出符合条件的候选时读取单独的插空结果。历史单行通过样本、图像和原读 ID 核对，公式与表格沿用固定输出。所有输入都保留，不能传入删除触顶行的表。

```bash
python scripts/score_revisions.py --root "$root" --frozen "$root/minisets.csv" \
  --input "$root/historical-all.csv" "$root/vis-history.csv" "$root/val-all.csv" \
  "$root/transfer-all-v2.csv" "$root/recheck-all.csv" "$root/grid-results.csv" \
  "$root/cells.csv" "$root/block-check-docs.csv" "$root/block-check-legacy.csv" \
  "$root/block-check-paired.csv" "$root/block-check-stress.csv" \
  --output "$root/revisions.csv" --markdown "$root/revisions.md"
```

`vs_baseline_` 与 `vs_review_` 分别以原读、固定版为基准，包含差值、按组配对区间、改好改坏数和全对得失。两版分数相同时也可能改变了文本。`execution` 区分使用同一输出、直接运行、离线按图复现、区块检查和词框重算。仅检查部分完整批次时可以用 `--subset`，按需再加 `--legacy` 或 `--words`。Markdown 只在全量评分通过后生成，随附的超链接指向文档目录结构。

### 调换局部拼写和整段改读的顺序

[顺序比较](records/2026-12-27-spelling-priority.md)使用部分已选页面上的其他段落。新段落需要前面的词框清单，且会从原图重新生成所有分支。追加 `--cached` 时不再推理。几批过去的区块使用原有的逐行与拼写观察。单图直接用 `local_first` 无需这些记录。

```bash
python scripts/build_sibling_blocks.py
python scripts/probe_spelling_priority.py --root "$root" --cohorts sibling_blocks \
  --output "$root/priority-new.csv"
python scripts/probe_spelling_priority.py --root "$root" --upstream-root "$upstream" --cached \
  --cohorts mini archive --output "$root/priority-archive.csv"
python scripts/probe_spelling_priority.py --root "$root" --upstream-root "$upstream" --cached \
  --cohorts public_dev public_test screen_check screen_repeat paired_text --output "$root/priority-docs.csv"
python scripts/probe_spelling_priority.py --root "$root" --upstream-root "$upstream" --cached \
  --cohorts natural_text small_text --output "$root/priority-stress.csv"
python scripts/probe_spelling_priority.py --models paddle18 \
  --image data/benchmarks/sibling_blocks/extra_chaos_009_s0.png
```

### 将多处插空用于自动定位的词

[二次确认](records/2026-12-27-spaced-blocks.md)用上面的四份 `priority-*` 结果和相同的矩阵。先做 `--plan` 检查锁定的行、图和已存判定。正式运行复核尚未确认的 PP6 建议，并对影响主结果的修改从原图独立重跑。汇总表为 `spaced-blocks/scores.csv`，原样复算时追加 `--cached`。后两条单图命令不依赖矩阵。给正文时程序自动定位单词，给单个词时需要提供紧裁图。返回的 `extra_reads` 只含第一次插空未能确认后新增加的 VLM 读词次数。

```bash
python scripts/probe_spaced_blocks.py --root "$root" --upstream-root "$upstream" --plan
python scripts/probe_spaced_blocks.py --root "$root" --output "$root/spaced-blocks" --upstream-root "$upstream"
python scripts/probe_spaced_blocks.py --model paddle18 --scope paragraph \
  --image data/benchmarks/mini_suite/crops/chaos_194_s0.png
python scripts/probe_spaced_blocks.py --model paddle18 --scope word \
  --image data/benchmarks/word_regions/crops/sibling_chaos_034_2.png
```

### 同样只读一次，改变各处插空的宽度

[一次多处插空及后验词框检查](records/2026-12-27-distributed.md)需要前一节的结果。第二条可加 `--cached` 核对所有原读、词图证据、候选与独立重跑。第三条分别写入 `scores.csv` 和 `targets.csv`。前者的 `costs` 是分歧词的 VLM 复核数，后者的 `position` 只统计在对应框和对应字符处找到的新增完整目标。所有框条件仅用于核验。

```bash
python scripts/probe_distributed.py --root "$root" --output "$root/distributed" --plan
python scripts/probe_distributed.py --root "$root" --output "$root/distributed"
python scripts/score_distributed.py --root "$root" --output "$root/distributed"
python scripts/probe_distributed.py --model paddle16 --image data/benchmarks/mini_suite/crops/chaos_169_s0.png
```

最后一条只需图像和本地权重。默认只核对一张多处插空图。`--method local_first` 换成中间一处，`--method outside` 把空白放到两端。三种忽略核对词首尾标点的版本分别为 `distributed_trim`、`gap_trim`、`outside_trim`。两遍方案为 `spaced_check` 和 `two_trim`。这些分支不修改原 `revised`。

### 只把新核实的字母放回段落

[限制额外修改](records/2026-12-27-trim-repair.md)以已核对的 `distributed` 为输入。单图模式对同一读法同时给出严格、去边缘标点和保留上下文的结果。

```bash
python scripts/probe_trim_repair.py --root "$root" --output "$root/trim-check" --plan
python scripts/probe_trim_repair.py --root "$root" --output "$root/trim-check"
python scripts/probe_trim_repair.py --model paddle16 --image data/benchmarks/mini_suite/crops/chaos_283_s0.png
```

### 扩大自动候选集合

[规则和计数](records/2026-12-27-expanded-words.md)沿用 `distributed` 和 `printed`。先完成这两组及其评分。只有比较方法时才需要旧结果。单图命令直接读取像素。前两条命令可以加 `--cached` 复核已有记录。

```bash
python scripts/probe_expanded_words.py --root "$root" --output "$root/expanded" --plan
python scripts/probe_expanded_words.py --root "$root" --output "$root/expanded" --run
python scripts/score_expanded_words.py --root "$root" --output "$root/expanded" --upstream-root "$upstream"
python scripts/read_expanded.py --model paddle16 data/benchmarks/mini_suite/crops/chaos_169_s0.png
```

### 按行内置信度安排词图复核

[等预算筛选](records/2026-12-27-ranked-words.md)需要完整的 `expanded`。核对每行的实际贪心帧与词图位置，再复用既有结果。单图模式只复读入选的词图。

```bash
python scripts/probe_ranked_words.py --plan --root "$root" --output "$root/ranked-v2"
python scripts/probe_ranked_words.py --run --root "$root" --output "$root/ranked-v2"
python scripts/probe_ranked_words.py --score --root "$root" --output "$root/ranked-v2" --upstream-root "$upstream"
python scripts/audit_ranked_costs.py --root "$root" --output "$root/ranked-costs.csv"
python scripts/read_ranked.py --model paddle16 data/benchmarks/mini_suite/crops/chaos_169_s0.png
```

### 检验词框是否截掉了边缘笔画

[边缘笔画对照](records/2026-12-27-word-edges.md)依赖 `expanded` 的完整结果。单图入口只在通过核对的新增词首或词尾修改上多读一张图，无需归档。计分另写 `edges.csv`，统计各视图读回前一拼写或支持新拼写的次数。

```bash
python scripts/probe_word_edges.py --root "$root" --output "$root/word-edges" --plan
python scripts/probe_word_edges.py --root "$root" --output "$root/word-edges" --run
python scripts/probe_word_edges.py --root "$root" --output "$root/word-edges" --score --upstream-root "$upstream"
python scripts/read_edge_words.py --model paddle16 data/benchmarks/public_mini/crops/odb_0284_003.png
```

### 相同的末行，改变上文的格式

[点线和评分](records/2026-12-28-row-end.md)同时检查原始裁图、合成清单和两种给定历史。需要已登记的 DejaVu Sans、宋体和本地 OmniDocBench 1.6 原始页面。可将字体文件路径改为相同摘要的本地位置。第二条可加 `--cached`，最后一条只复核 `expanded` 承接的 876 张正文及其原有读法。

```bash
python scripts/probe_row_end.py --output "$root/row-end" --zh /mnt/c/Windows/Fonts/simsun.ttc --plan
python scripts/probe_row_end.py --output "$root/row-end" --zh /mnt/c/Windows/Fonts/simsun.ttc
python scripts/score_row_end.py --root "$root" --output "$root/row-end" --upstream-root "$upstream"
```

### 同一入口核对复核后的段落

[组合规则](records/2026-12-28-checked.md)把必要的词内修改带回底稿，再核对末行数字。单图命令只需要模型和图像。默认只查有分歧、定位不足和较弱的词。追加 `--all-words` 用于全查对照。范围为 `word`、`line`、`formula` 或 `table` 时和前文的 `read_evidence.py` 完全相同。

```bash
python scripts/read_checked.py --model paddle16 --scope paragraph data/benchmarks/mini_suite/crops/chaos_169_s0.png
python scripts/read_checked.py --model paddle18 --scope paragraph --all-words data/benchmarks/mini_suite/crops/chaos_194_s0.png
```

原 375 张及开发 391 张从原始图像开始的[直接运行命令](#直接跑原来的-375-项-mini)给出各项指标和去重后的对照。以下诊断使用这两批的结果。

[按替换字母拆开](../scripts/audit_spelling_types.py)时，先排除只有一个标签的同词对。原 375 张中有 103 个可区分目标，开发清单有 102 个。把小写 e 改为 c、其余小写 c/e/o 之间的互换和其他替换分为互斥的三组。另按字母是否在整词边缘分成两组。只看完整单词，分别统计两种拼写都出现、只出目标、只出常用词或两者都没有。三组是看过原清单部分修改及两批标签分布后划分的，只作描述。

```bash
python scripts/audit_spelling_types.py --root "$root" --output "$root/spelling-types.csv"
```

另可[相对上轮、固定版、修订版重算](records/2026-12-28-checked-history.md)三组配对差。需要 `legacy/mini`、`history/vis_check` 和 `mini-direct`。先加 `--history-only` 可只复核 81 个历史端点，无需 `checked-direct`。

```bash
python scripts/compare_checked_history.py --root "$root" --upstream-root "$upstream" --output "$root/checked-history.csv"
```

[六种更早的解码方法](records/2026-12-28-archived-decoders.md)从本地 `runs/ds_dcd_lockbox/mini_lock` 读取两版 Paddle 的 14 份旧文件。另需 `legacy/mini`、`mini-direct` 和 `checked-direct`。第一条只比较原读，第二条核对新组合，第三条检查结构和公式。第三条需按[本地 CDM 步骤](records/2026-12-27-cdm.md)设置同一渲染环境。已有全部配对结果可加 `--cached` 只检查缓存。缺少旧文件时仍能独立运行[新的直接评测](#直接跑原来的-375-项-mini)。

```bash
python scripts/compare_archived_decoders.py --native
python scripts/compare_archived_decoders.py
python scripts/audit_archived_structure.py --font /mnt/c/Windows/Fonts/simkai.ttf --verify-checked
```

[表格列数检查](records/2026-12-28-table-width.md)只对特定的 OTSL 打开，和已固定的表格分数另列。单图直接从新的表格读法开始。评测需要上述旧记录、`legacy`、`docs`、`blocks`、`checked-direct`、`checked-dev`。只检查前 348 张历史表可以加 `--history-only`，并另选输出路径。

```bash
python scripts/read_table_width.py --model paddle16 data/benchmarks/mini_suite/crops/real5_jiaocaineedrop_jiaocai_needrop_en_1826_table1.png
python scripts/audit_table_width.py --output "$root/table-width.csv"
```

[直接使用 PP6 及局部复制对照](records/2026-12-28-text-readers.md)第一步只启动 PP6，需要本地两份原始 mini 和 `printed/mini` 的 192 个历史区块。若要核对已有记录，把 `--run` 换成 `--cached`。第二步还需要 `history/vis_check`、`history/vis_dev`、`checked-direct` 与 `checked-dev`。只从历史取确定输入上的 VLM 读法，重新加载词表检查编码，不需要重新加载 VLM 权重。

```bash
python scripts/compare_text_readers.py --root "$root" --output "$root/text-readers" --run
python scripts/compare_text_readers.py --root "$root" --output "$root/text-readers" --upstream-root "$upstream" --score
```

[印刷汉字校验](records/2026-12-28-printed-glyphs.md)另作诊断。以下字体来自本地，第一条只测候选之间的判断。第二条批量评分还需要 `text-readers`、`checked-direct` 和 `checked-dev`。单图不需要之前的结果。这里的示例图片是之前保存在本地的合成原图。

```bash
fonts=/mnt/c/Windows/Fonts
python scripts/audit_printed_glyphs.py --controls \
  --font "$fonts/msyh.ttc" --font "$fonts/simsun.ttc" --font "$fonts/simhei.ttf" --font "$fonts/simfang.ttf" \
  --other "$fonts/simkai.ttf" --other "$fonts/Deng.ttf" --other "$fonts/NotoSansSC-VF.ttf"
python scripts/audit_printed_glyphs.py --root "$root" --upstream-root "$upstream" \
  --font "$fonts/msyh.ttc" --font "$fonts/simsun.ttc" --font "$fonts/simhei.ttf" --font "$fonts/simfang.ttf"
python scripts/read_printed_glyphs.py --model paddle18 \
  --font "$fonts/msyh.ttc" --font "$fonts/simsun.ttc" --font "$fonts/simhei.ttf" --font "$fonts/simfang.ttf" \
  runs/cross_task_pilot/images/text/txt_zh_look_03_strong_pert_clear.png
```

在上述两套整批转录和 PP6 的 `--run` 完成后，按[邻词和同段竞争拼写](records/2026-12-28-spelling-neighbors.md)逐项复核实际位置。`--plan` 只读清单、输入摘要和邻词标签。这些标签不参与推理。

```bash
python scripts/audit_spelling_neighbors.py --root "$root" --output "$root/spelling-neighbors.csv"
```

批量核对承接 `ranked-v2`、`trim-check` 和 `distributed` 的逐图记录。第一条重算位置、拼写和实际要核验的图，第二条对原 mini 全部段落和其他有改动的段落运行完整单图流程，可加 `--cached` 核对。第三条汇总段落的各批指标、按文件去重的变化和词图位置。最后一条需要前文的 `evidence-mini/audit.csv`，逐张核验后复用非段落的输出，写到 `checked/mini.csv`。不把额外词图次数当作总延时。

```bash
python scripts/probe_checked.py --plan --root "$root" --output "$root/checked"
python scripts/probe_checked.py --root "$root" --output "$root/checked"
python scripts/score_checked.py --root "$root" --output "$root/checked" --upstream-root "$upstream"
python scripts/score_checked.py --root "$root" --output "$root/checked" --upstream-root "$upstream" --mini
```

### 词框碰到图边时保留原字

[图边保护和缺失笔画](records/2026-12-28-frame-words.md)是单独的后验检查。第一条只需图片与模型，`checked` 是组合读法，`pred` 是再加边界保护的结果。第二条需要前面的 `checked`、`ranked-v2` 以及本地原页，读回两个已知的词，复算所有段落的保护决定并从原图验证发生改变的输出。可加 `--cached` 复核。额外保护没有加入 375 和 391 项的主读法。

```bash
python scripts/read_frame_words.py --model paddle18 data/benchmarks/full_suite/crops/chaos_196_s0.png
python scripts/probe_frame_words.py --root "$root" --output "$root/frame-words"
```

### 在新词框中主动删去起笔

[同源错误对照](records/2026-12-28-letter-clipping.md)在重建完下文的 `word_recheck`、`case_controls` 等词图清单后执行。校验本地 FUNSD 训练压缩包与输入摘要，固定排版位置，分别读取六个视图。重算把 `--run` 换为 `--cached`。每个方向和模型下，`gain` 表示去掉首部后共同读出目标替换的次数减去本行条件下的次数。

```bash
python scripts/probe_letter_clipping.py --output "$root/letter-clipping" --plan
python scripts/probe_letter_clipping.py --output "$root/letter-clipping" --run
```

[拼写相同、裁图不同的对照](records/2026-12-28-same-spelling.md)复用已经读取的六个视图。第一张表为去重与墨量对照，第二张表对照两位读者看到同一份表单还是不同表单里的同一个词。

```bash
python scripts/audit_same_spelling.py --source "$root/letter-clipping" --output "$root/same-spelling"
```

### 放宽英文词的修改范围

[整词一致性检查](records/2026-12-27-word-agreement.md)单列为探索。重建清单需要之前的词框和 FUNSD 训练页。核对旧决定还需要 `word-control`、`word-once` 两个目录。新识别从每张词图开始，不读取历史判断。复算可在第二条命令后追加 `--cached`。单图入口只执行 `letter_match`，无需旧的判断目录。

```bash
python scripts/build_word_recheck.py
python scripts/probe_word_agreement.py --root "$root" --output "$root/word-agreement"
python scripts/probe_word_agreement.py --models paddle18 --image data/benchmarks/word_regions/crops/sibling_chaos_009_0.png
```

### 复核英文字母与大小写

对现有 1,748 个词框，[区分大小写变动](../scripts/audit_word_case.py)先按原清单复算所有精确匹配，再忽略 ASCII 字母的大小写。另有[294 个不同拼写的对照](records/2026-12-27-case-transfer.md)。需要原 FUNSD 训练页压缩包和既有七张词清单。第二条根据锁定记录核对新图。第三条在三款模型上实际生成原图、同宽度补白和插空图，以及独立 PP6。保留输出目录和设备参数，另加 `--cached` 复核分数。最后一条给出单图入口。将 `case_gap` 改成 `case_only` 只在大小写分歧时听取 PP6，或用 `vlm_gap`、`vlm_pad` 仅依赖原模型。

```bash
python scripts/audit_word_case.py --root "$root/word-agreement" --output "$root/word-case.csv"
python scripts/build_case_controls.py
python scripts/probe_case_transfer.py --output "$root/case-transfer"
python scripts/probe_case_transfer.py --model paddle18 --method case_gap \
  --image data/benchmarks/word_regions/crops/sibling_chaos_009_0.png
```

### 在给定的单词框里还原纯文本格式

[格式对照](records/2026-12-27-evidence.md#已经有了单词复核还剩下多少格式错误)复用 `gap_once` 所需的读法。只针对明确要求纯英文单词的图，不用于公式或混合排版。程序按原规则确认一次单字母分歧。只有原读未触顶时，才剥去规定的一层下划线公式，或者在字母完全一致时采用 PP6 的大小写。单图入口无需提供词表或正确拼写。复算结果时需要上述 `word-agreement`、`case-transfer` 的完整记录和评分文件，检查原读、单用 PP6 和原 `gap_once` 的整词指标是否全部复现。三条单图命令分别覆盖单字母核验、下划线和纯大小写。

```bash
python scripts/check_word_format.py --model paddle18 --image data/benchmarks/word_regions/crops/sibling_chaos_009_0.png
python scripts/check_word_format.py --model paddle16 --image data/benchmarks/word_regions/crops/case_81574683_1.png
python scripts/check_word_format.py --model ovis --image data/benchmarks/word_regions/crops/case_00860012_00860014_0.png
python scripts/check_word_format.py --root "$root" --output "$root/word-format.csv"
```

### 保持段落画布不变，在原位保留或遮掉一个词

[相同目标的紧裁与原位试验](records/2026-12-27-word-canvas.md)需要上面两组额外结果 `priority-new.csv`、`word-agreement/effects.csv` 和它们的原始观察。对照包括只用 PP6 按行拼接、保持画布的贪心结果、紧裁时保留空格的 VLM 读法。只对指定位置做干预，本项需要标注。结果见 `word-canvas/scores.csv`，可追加 `--cached` 检查。

```bash
python scripts/probe_word_canvas.py --root "$root"
```

### 分开改变字号和空白范围

[词框尺度检验](records/2026-12-27-word-scale.md)复用上面的 `word-canvas`、`word-agreement` 与 `case-transfer`。紧裁和各个新画布统一走单词路径。运行后在 `word-scale/scores.csv` 检查两种历史调用的差异、精确匹配、触顶和交换检验，`pairs.csv` 保留两种拼写都正确的计数。第一条可用 `--cached` 重算，第二条仅对一个词做一次留白识别。

```bash
python scripts/probe_word_scale.py --root "$root" --output "$root/word-scale"
python scripts/probe_word_scale.py --image data/benchmarks/word_regions/crops/sibling_chaos_009_0.png --model paddle18
```

[按需补读留白词](records/2026-12-27-word-fallback.md)在 `word-scale`、`word-agreement`、`case-transfer` 全部结束后运行。第一条在 `word-fallback/scores.csv` 对照三种补读，在 `literal.csv` 单独检查格式影响。可追加 `--cached` 核对已写入的读数。第二条只传一个已裁好的词。它从头执行判断，最多用同一 VLM 读三次，PP6 读一次，输出保留大小写及公式包装。

```bash
python scripts/probe_word_fallback.py --root "$root" --output "$root/word-fallback"
python scripts/probe_word_fallback.py --image data/benchmarks/word_regions/crops/sibling_chaos_034_2.png --model paddle18 --device cpu
```

### 自由生成里的首个竖杠

[首个符号对照](records/2026-12-27-first-separator.md)需要对应各批的 `line_prefilter` 全量转录。在遮挡子集上强制的第一个 ID 不参与后续分隔计数。各批 CER 仍保留所有 VisCGEC 行。两份结果保存到各自目录的 `scores.csv`。复算时保持设备参数不变，追加 `--cached`。

```bash
python scripts/probe_first_separator.py --groups recheck grid_check --output "$root/separator-dev"
python scripts/probe_first_separator.py --groups transfer followup --output "$root/separator-test"
```

同图跨设备检查在原有两条命令上指定 `--device cpu`，输出目录分别改为 `separator-cpu` 和 `separator-test-cpu`。不要覆盖已有 GPU 结果。两端各以同设备的 `native_replay` 为拦截对照。图像路径、原始 ID、单张输出都只保留在本机。

### 复核没有自回归前缀的字符识别

[竖杠对照](records/2026-12-27-ctc-layout.md)使用相同的 119 次自然遮挡和 76 份受控画布。需要 `aux-grid-cpu`、`layout-cpu` 以及 `separator-dev`、`separator-test` 的原始记录。只运行 CPU。追加 `--cached` 可重新核对图像和评分。输出的 `effects.csv` 保留全部行与只看被遮挡行两个分母。

```bash
python scripts/probe_ctc_layout.py --root "$root" --font /mnt/c/Windows/Fonts/simkai.ttf \
  --output "$root/ctc-layout"
```

## 重建各批次的指标对照

只使用随文提供的聚合数据，可以不加载图像和模型直接重建三模型逐项对照。每批都有原指标、方向和图数。使用分开的输出名，避免覆盖输入。三款模型缺一、原 375 张与分项复算任一分数或区间对不上、预定的正文读法发生变化，都会停止。

```bash
python scripts/summarize_checked.py --output "$root/checked-table.csv"
```

如果要用自己完整跑出的数据，在命令中加 `--from-runs --source "$root"`。从该目录读取 `revisions.csv`、`spaced-blocks/scores.csv`、`checked/scores.csv`、`checked-direct/scores.csv` 和 `checked-dev/scores.csv`。另有 `checked-table.md` 展示原读、上轮读法及本次组合的分数，`checked-table.inputs.json` 记录输入与输出的摘要。

## 图和表

```bash
python scripts/export_evidence.py --kind lines --input "$root/transfer-final.csv" \
  --output "$root/transfer-native.csv"
python scripts/export_evidence.py --kind documents --input "$root/docs-final.csv" "$root/archive-final.csv" \
  --output "$root/doc-native.csv"
python scripts/plot_evidence.py --cohort transfer --scores "$root/transfer-final.csv" \
  --stops "$root/stops-held/effects_32.csv" --routes "$root/routes-held/effects_32.csv" \
  --positions "$root/position-v2/effects_32.csv" "$root/position-transfer/effects_32.csv" \
  "$root/natural-edges/effects.csv" --words "$root/vote-test.csv" \
  --output "$root/figures" --formats svg png pdf
python scripts/explore_evidence.py --native "$root/transfer-native.csv" "$root/doc-native.csv" \
  --votes "$root/vote-test.csv" "$root/word-totals.csv" --output "$root/overview-sample.html"
```

离线页面只需本地浏览器。可给 `--native` 添加其他批次的同类聚合表，`--votes` 可合并原先的投票表和五图复核表，`--cdm` 接受单独的 CDM 表。相同批次、集合、协议、任务、模型、指标和方法只能出现一次。数字列采用指标原始方向，区间图统一向右表示改善。改对、改坏按单个输入是否达到满分统计。

需要合并同一任务的追加对照时，用 `--supplement` 读取独立的评分表。相同位置的原读只展示一次。若共有的分数、样本数、来源组、已有的配对区间或改对改坏数不一致，导出会报错。逐行补救表缺少协议列，必须在主体表中有唯一协议和相同的原读结果。下列命令合并历史和本轮批次。合并后的 CDM 来自上面的三次渲染评分，随报告保存在 `docs/records/evidence/cdm.csv`。其余两张报告表来自 375 项修订版和整块的分散插空复核。若复现了不同模型，请用对应的三个本地输出替换报告表。

```bash
python scripts/score_evidence.py --matrix "$root/docs" --upstream-root "$upstream" \
  --cohorts public_dev public_test screen_check screen_repeat hme_dev hme_check \
  --output "$root/docs-complete.csv"
python scripts/score_evidence.py --matrix "$root/paired" --upstream-root "$upstream" \
  --cohorts paired_text --output "$root/paired-final.csv"
python scripts/score_paragraph_edge.py --matrix "$root/docs" --upstream-root "$upstream" \
  --cohorts public_dev public_test screen_check screen_repeat --appendix --require-paragraph \
  --output "$root/edge-docs.csv"
python scripts/score_paragraph_edge.py --matrix "$root/legacy" --upstream-root "$upstream" \
  --cohorts mini archive --require-paragraph --output "$root/edge-legacy.csv"
python scripts/score_paragraph_edge.py --matrix "$root/paired" --upstream-root "$upstream" \
  --cohorts paired_text --appendix --require-paragraph --output "$root/edge-paired.csv"
python scripts/score_paragraph_edge.py --matrix "$root/stress" --upstream-root "$upstream" \
  --cohorts natural_text small_text --require-paragraph --output "$root/edge-stress.csv"
python scripts/export_evidence.py --kind lines \
  --input "$root/historical-all.csv" "$root/vis-history.csv" "$root/val-all.csv" \
    "$root/transfer-all-v2.csv" "$root/recheck-all.csv" "$root/grid-results.csv" \
  --output "$root/line-overview.csv"
python scripts/export_evidence.py --kind documents \
  --input "$root/review-history.csv" "$root/review-docs.csv" "$root/review-paired.csv" \
    "$root/review-blocks.csv" "$root/review-stress.csv" \
  --supplement "$root/docs-complete.csv" "$root/archive-final.csv" "$root/paired-final.csv" \
    "$root/blocks-all.csv" "$root/stress-all.csv" "$root/edge-docs.csv" \
    "$root/edge-legacy.csv" "$root/edge-paired.csv" "$root/edge-stress.csv" \
    "$root/rows-docs.csv" "$root/rows-legacy.csv" "$root/rows-paired.csv" \
    "$root/rows-stress.csv" "$root/funsd.csv" "$root/phase-scores-v2.csv" \
    docs/records/evidence/mini-direct.csv docs/records/evidence/spaced-blocks.csv \
  --output "$root/doc-overview.csv"
python scripts/explore_evidence.py --native "$root/line-overview.csv" "$root/doc-overview.csv" \
  "$root/checked-audit/panels.csv" \
  --votes "$root/vote-test.csv" "$root/word-totals.csv" --cdm docs/records/evidence/cdm.csv \
  --output "$root/index.html"
```

每次运行都要保存清单摘要、模型标识、配置及种子。不同浮点精度、模型版本、批量可能改变少数边界样本。已有结果不应被新版本覆盖。同一次实验的诊断和正式转录共享样本的情况以各协议为准。

### 同一段里的两种拼写对调

[配对和判定规则](records/2026-12-28-repeated-spelling.md)只涉及已分析的 399 张图中的 30 页。需要原 mini、开发清单、两批已有的 60 个异常段落和同页其他块的清单与图片。先核对散列、原图与两处的位置。第二条会实际提交 120 张图给每款识别器。最后一条直接由缓存核对、重新评分。

```bash
python scripts/probe_repeated_spelling.py --plan
python scripts/probe_repeated_spelling.py
python scripts/probe_repeated_spelling.py --cached
```

只查看 `$root/repeated-spelling/scores.csv` 中 `subset=all` 的行可得主表，`tests.csv` 是按页的两个配对比较族联合校正的结果。PP6 独立读数在三款模型下重复校验，算一种读法。

### 只让原 VLM 改动整段里的字母

[整段插空的设计](records/2026-12-28-paragraph-gaps.md)不依赖 PP6，要求有这三款模型的原生解码环境及前文使用的上游指标。第一条单图最多生成三次。评测每张最多四次，额外一个是匹配画布对照。各阶段的转录不能互相提供输入。先导 36 张，原 mini 里有 216 个正文区块，另一份开发清单 224 个。上游目录按前文设置。加 `--cached` 可以不加载模型核对已完成的阶段。

```bash
python scripts/read_paragraph_gaps.py --model paddle18 data/benchmarks/mini_suite/crops/chaos_370_s0.png
python scripts/benchmark_paragraph_gaps.py --stage pilot
python scripts/benchmark_paragraph_gaps.py --stage lock
python scripts/benchmark_paragraph_gaps.py --stage dev
```

### 固定整张图，单独改前面已经写出的拼写

先跑完同一段里的两种拼写对调。[历史与印刷分开的对照](records/2026-12-28-spelling-history.md)取同一份原图转录构造三款模型的前缀。只在给定前缀的实验中使用标注。规划时只需分词器及上一步的结果。第二条运行前缀对照、缓存交换与条件生成，最后一条从原始记录重算。

```bash
python scripts/probe_spelling_history.py --plan
python scripts/probe_spelling_history.py
python scripts/probe_spelling_history.py --cached
```

`$root/spelling-history/effects.csv` 中的 `primary=True` 标出 21 个预定比较。`words.csv` 统计完整续写词，`audit.csv` 给出可用页数、分词变化和复算误差。每页的多张图和多次生成共用一个统计单位。

### 原位交替读词，用整段复核

[分开的词图如何回到原文](records/2026-12-28-partial-context.md)仅使用当前 VLM。在原料相同的情况下，把原图的不同区域分别读完。单图主方法保持画布与网格，共一至三次解码。完整实验另做分半和分三份的对照。先导 36 张在 CPU 独立检查，另两组使用 GPU。三批的缓存按阶段分开，追加 `--cached` 只重算，并核对先前的设备、代码和输入摘要。

```bash
python scripts/read_partial_context.py --model paddle16 data/benchmarks/mini_suite/crops/chaos_372_s1.png
python scripts/benchmark_partial_context.py --stage pilot --device cpu
python scripts/benchmark_partial_context.py --stage lock
python scripts/benchmark_partial_context.py --stage dev
```

每批在 `$root/partial-context` 下单列目录。`scores.csv` 给出最后的段落成绩，`fields.csv` 只检查已标注的目标在各局部图中能否读出，`tests.csv` 报告九项配对对照。

### 同一段中其他词的字形

只读一次 VLM 可以使用[同段字形比对](records/2026-12-28-glyph-neighbors.md)或[加上定位与分差检查](records/2026-12-28-matched-letters.md)。提供本机字体文件只为估计字符宽度，不以重画出来的文字作对照。例图需要前面准备的同页段落。第一组命令可以换成任意已有的正文图，不需要任务标注或其他轨迹。不加 `--base checked` 时不运行 PP6。返回中 `before` 为原来的整段转录，`offers` 是后一个入口的初选，`results.matched.edits` 为最终接受的改动，`index` 和 `references` 对应同一份起始文本中的字符下标。

```bash
python scripts/read_glyph_neighbors.py --font /mnt/c/Windows/Fonts/times.ttf --model paddle18 \
  data/benchmarks/sibling_blocks/extra_chaos_350_s0.png
python scripts/read_matched_letters.py --font /mnt/c/Windows/Fonts/times.ttf --model paddle18 \
  data/benchmarks/sibling_blocks/extra_chaos_350_s0.png
python scripts/read_matched_letters.py --font /mnt/c/Windows/Fonts/times.ttf --model paddle18 --base checked \
  data/benchmarks/sibling_blocks/extra_chaos_271_s0.png
```

每块图上的两种起点各用自己的文字作为参照。先跑完上面的[两批直接复核](#直接跑原来的-375-项-mini)、[两种拼写互换](#同一段里的两种拼写对调)或[历史段落汇总](#同一入口核对复核后的段落)中相应的一组。下面的计算只需 CPU。前两条依次复核两份 mini，接下来两条复核对调的词，最后一条独立复核 876 张历史图。后一个脚本会在相同输入上核对前一个脚本的整段转录。每个位置只从当前输入借字，评测仍按原来的来源和指标分开。

```bash
python scripts/audit_glyph_neighbors.py --font /mnt/c/Windows/Fonts/times.ttf
python scripts/audit_matched_letters.py --font /mnt/c/Windows/Fonts/times.ttf --stage mini
python scripts/audit_glyph_neighbors.py --font /mnt/c/Windows/Fonts/times.ttf --crossed
python scripts/audit_matched_letters.py --font /mnt/c/Windows/Fonts/times.ttf --stage crossed
python scripts/audit_matched_letters.py --font /mnt/c/Windows/Fonts/times.ttf --stage history
```

## 只用当前段落中的字母

[字形核对](records/2026-12-28-letter-geometry.md)有两个入口。加 `--single` 时只在原始段落上生成一次，不用 PP6。默认的 `shape_checked` 从 `checked` 继续，二者都在当前图中找参考字母，新增步骤只在 CPU 运行。把下面的字体路径改为本机文件。运行时不需要安装整套字体。替换字体会改变字宽和笔画区间，复现原分数请核对协议中的字体摘要。

```bash
python scripts/read_shape_check.py --font /mnt/c/Windows/Fonts/times.ttf --model paddle18 --single \
  data/benchmarks/mini_suite/crops/chaos_194_s0.png
python scripts/read_shape_check.py --font /mnt/c/Windows/Fonts/times.ttf --model ovis \
  data/benchmarks/mini_suite/crops/chaos_312_s0.png
```

每行 JSON 的 `prior_text` 是字形核对前的文字，`letters.edits` 给出接受的修改、在这个字符串里的位置及支持它的两个字母。坐标为词框，位置按 Python 字符串下标从零开始。最终输出为 `pred`。接受或放弃都会返回结果。对单行、单词、公式和表格，去掉 `--single` 并传相应的 `--scope`，与 `read_checked.py` 相同，不需要字体。

下面的整表从原图运行，不依赖旧转录。沿用[上游计分依赖](#直接跑原来的-375-项-mini)。`--plan` 只验清单、参数、字体和模型文件，`--cached` 要求转录已经存在并符合协议。两次写入各自的 `runs/evidence/shape-*`。文件 `scores.csv` 是相对原模型的三十项，`increment.csv` 是与加字形核对前相比的十二项，`targets.csv` 记录完整词和位置。

```bash
python scripts/benchmark_shape_check.py --font /mnt/c/Windows/Fonts/times.ttf --split lock --plan
python scripts/benchmark_shape_check.py --font /mnt/c/Windows/Fonts/times.ttf --split lock
python scripts/benchmark_shape_check.py --font /mnt/c/Windows/Fonts/times.ttf --split lock --cached
python scripts/benchmark_shape_check.py --font /mnt/c/Windows/Fonts/times.ttf --split dev --plan
python scripts/benchmark_shape_check.py --font /mnt/c/Windows/Fonts/times.ttf --split dev
python scripts/benchmark_shape_check.py --font /mnt/c/Windows/Fonts/times.ttf --split dev --cached
```

若要拆开看每项条件，先运行上节 `audit_matched_letters.py` 的相应部分。下面三条命令只用 CPU，分别检查两份小集、30 页对调和 876 张历史图。最后一条中的额外字体只用于改变最后一步的几何条件。

```bash
python scripts/audit_letter_geometry.py --font /mnt/c/Windows/Fonts/times.ttf --stage mini
python scripts/audit_letter_geometry.py --font /mnt/c/Windows/Fonts/times.ttf --stage crossed
python scripts/audit_letter_geometry.py --font /mnt/c/Windows/Fonts/times.ttf --stage history \
  --other /mnt/c/Windows/Fonts/arial.ttf --other /mnt/c/Windows/Fonts/cambria.ttc \
  --other /mnt/c/Windows/Fonts/cour.ttf
```

## 让模板也来核实候选

[字体与同段对照](records/2026-12-28-letter-templates.md)只处理段落。`--single` 一次生成，默认调用 `checked`。两种起点都能在 JSON 中分别查看 `prior_text`、`shaped`、`pred`，对应几何核对前、后及增加模板核对后的读数。`template_edits` 只含后来接受的修改。复算用上节相同字体、图片与观察记录，输出到 `runs/evidence/letter-templates`。不需要在 GPU 上重读这些图片。增量文件中 `baseline` 是几何核对后，`source` 是核对前。统计检验针对新增步骤。

```bash
python scripts/read_letter_templates.py --font /mnt/c/Windows/Fonts/times.ttf --model paddle18 --single \
  data/benchmarks/sibling_blocks/extra_chaos_009_s0.png
python scripts/read_letter_templates.py --font /mnt/c/Windows/Fonts/times.ttf --model ovis \
  data/benchmarks/sibling_blocks/extra_chaos_428_s1.png
python scripts/audit_letter_templates.py --font /mnt/c/Windows/Fonts/times.ttf --stage history
python scripts/audit_letter_templates.py --font /mnt/c/Windows/Fonts/times.ttf --stage mini
python scripts/audit_letter_templates.py --font /mnt/c/Windows/Fonts/times.ttf --stage crossed
```

## 定位到相邻词之后

[整词与单字母对照](records/2026-12-28-marked-letter.md)复用早先设置的相邻词。先完成 `text-readers`、两份 `checked` 和上面的 `letter-templates` 中的 `mini`。以下只做评分，输出到 `runs/evidence/marked-letter`。第一条只验邻词与目标的对应。

```bash
python scripts/audit_marked_letter.py --plan
python scripts/audit_marked_letter.py
```

## 两个字形步骤各花多长时间

和 `profile_checked.py` 取相同的 24 个段落。每款模型加载两种起点，各预热一次，逐图跑两轮，前后顺序对调。给两个 CPU 核对步骤各单独计时，包含重新打开图像和必要的文本编码。起点是实际生成时间。各段结束时同步 CUDA，计时含同步开销。对每条请求的原读、起点、几何结果、最后输出与原来评测逐一比对摘要。尽量保持 GPU 空闲，两个脚本不要同时运行。设置以下 CPU 线程数是为了复现本项计时。可先加 `--plan` 复核样本，用 `--cached` 复算已有观测。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/profile_letter_templates.py --font /mnt/c/Windows/Fonts/times.ttf --model paddle18 --output "$root/time-letters-paddle18.csv"
python scripts/profile_letter_templates.py --font /mnt/c/Windows/Fonts/times.ttf --model paddle16 --output "$root/time-letters-paddle16.csv"
python scripts/profile_letter_templates.py --font /mnt/c/Windows/Fonts/times.ttf --model ovis --output "$root/time-letters-ovis.csv"
```

`ratio` 用原模型直接抄录的总时间作分母，`relative` 用各自起点。`geometry_s` 与 `template_s` 是两项的单次平均秒数。按文档或页重采样一万次，重复计时始终与同一份输入保留在一起。区间不反映其他机器、软件版本或冷启动的开销。

## 从单字证据到整词

[单字证据可能共享错误](records/2026-12-28-word-fit.md)。以下入口在段落中把候选字母放回完整的词里检验。用 `--scope` 指定任务，段落另需本机字体。默认起点沿用 `checked`，段落以外保持该读法。加 `--single` 后所有任务都只用原模型读一次，不调用 PP6。此时段落仍做字形和整词检查，其他任务只输出原读。实际使用时可将示例换为自己的图片。

```bash
python scripts/read_ocr_repair.py --model paddle18 --scope paragraph --single \
  --font /mnt/c/Windows/Fonts/times.ttf data/benchmarks/mini_suite/crops/chaos_316_s0.png
python scripts/read_ocr_repair.py --model ovis --scope paragraph \
  --font /mnt/c/Windows/Fonts/times.ttf data/benchmarks/mini_suite/crops/chaos_327_s0.png
```

`prior_text` 是本次核对前的文字，`shaped` 是几何结果。`templated` 是前一节的对照终点。`word_proposals` 给出候选和拟合度，`word_edits` 只记相对于 `shaped` 的追加修改，`pred` 为最终输出。复算需先完成上文相应的 `audit_letter_templates.py`。下面的段落指标中 `baseline` 是 `templated`，`source` 是 `prior_text`。定位和整词增减都以 `shaped` 为参考。只用 CPU。

```bash
python scripts/audit_word_fits.py --font /mnt/c/Windows/Fonts/times.ttf --stage history
python scripts/audit_word_fits.py --font /mnt/c/Windows/Fonts/times.ttf --stage mini
python scripts/audit_word_fits.py --font /mnt/c/Windows/Fonts/times.ttf --stage crossed
```

## 相同原读上的完整比较

[两种预算](records/2026-12-28-repair-mini.md)都在原有清单上逐项报告十个任务，另剔除两边共享的文档。这一节只需要最前面配置的三款模型、PP6、两份 mini、原评分依赖和字体。可以从原图直接运行。加上 `--plan` 预检，`--cached` 用本节自己的原模型读数重新做像素检查和评分。

```bash
python scripts/benchmark_ocr_repair.py --split lock --font /mnt/c/Windows/Fonts/times.ttf
python scripts/benchmark_ocr_repair.py --split dev --font /mnt/c/Windows/Fonts/times.ttf
```

已跑过[两份完整清单的联合复核](#直接跑原来的-375-项-mini)时，可用下方两条命令复用 GPU 读数，结果放到各自独立的目录。保留原先的设备名以核对推理设置。两种运行方式任选一组。

```bash
python scripts/benchmark_ocr_repair.py --split lock --font /mnt/c/Windows/Fonts/times.ttf \
  --from-checked "$root/checked-direct"
python scripts/benchmark_ocr_repair.py --split dev --font /mnt/c/Windows/Fonts/times.ttf \
  --from-checked "$root/checked-dev"
```

结果在 `$root/repair-lock` 和 `$root/repair-dev`。各自的 `single.csv` 与 `combined.csv` 都将最终读法和原读作比较，另保留相对先前 `checked` 的差值和胜负数。`distinct_` 开头的文件去除共享文档。`increment.csv` 单独检验联合复核后增加两项像素检查的收益。JSON 只供本地审计，包含逐项转录。

## 迁移到新短文和其他字体

[20 组控制短文](records/2026-12-28-printed-pairs.md)各用四种字体、三种成像，逐对改变一处拼写。先生成并核对 480 张图。第二条命令只测已给定两种文字时的像素检查，第三条命令在每张图上各用三款原模型单次生成。两份汇总相互独立。后两条都支持 `--cached`。

```bash
python scripts/probe_printed_pairs.py --fonts /mnt/c/Windows/Fonts --plan
python scripts/probe_printed_pairs.py --fonts /mnt/c/Windows/Fonts --fixed
python scripts/probe_printed_pairs.py --fonts /mnt/c/Windows/Fonts
```

结果在 `$root/printed-pairs`。给定文字的 `fixed.csv` 用 `normal_times`、`altered_times` 表示两种初始文字配同一个复核字体，`matched` 后缀表示告知实际字体。原模型的 `scores.csv` 从头到尾只给一种字体，`tests.csv` 将同一段落的全部渲染放在一起做交换检验。

## 从同一段文字估计字体

[逐种拼写排除后再选字体](records/2026-12-28-paragraph-fonts.md)是一项独立的段落实验。用本机七种字体，不需要提供图片的字体标注。单图入口只返回稳定选择，去掉 `--single` 则使用联合起点。

```bash
python scripts/read_paragraph_font.py --fonts /mnt/c/Windows/Fonts --model paddle18 --single \
  data/benchmarks/mini_suite/crops/chaos_316_s0.png
python scripts/read_paragraph_font.py --fonts /mnt/c/Windows/Fonts --model paddle16 \
  data/benchmarks/mini_suite/crops/chaos_327_s0.png
```

先完成上节的打印短文以及相应的 `audit_word_fits.py`。下列命令都只用 CPU，支持 `--cached` 校验记录并复算分数。前两条输出到 `$root/printed-fonts`，后三条到 `$root/paragraph-fonts`。

```bash
python scripts/compare_printed_fonts.py --fonts /mnt/c/Windows/Fonts --fixed
python scripts/compare_printed_fonts.py --fonts /mnt/c/Windows/Fonts
python scripts/audit_paragraph_font.py --fonts /mnt/c/Windows/Fonts --stage history
python scripts/audit_paragraph_font.py --fonts /mnt/c/Windows/Fonts --stage mini
python scripts/audit_paragraph_font.py --fonts /mnt/c/Windows/Fonts --stage crossed
```

`fixed` 指只用原定 Times New Roman，`pooled` 直接以全段决定。主条件 `stable` 做逐种拼写排除检查，`masked` 对所有图都移除相同三种字体再做此检查。最后一个条件不会根据图像的真实字体决定移除哪几种。

## 历史解码与目标位置的复算

[位置与旧解码对照](records/2026-12-28-repair-audit.md)使用 `repair-lock` 与 `repair-dev`，先完成上文[相同原读上的完整比较](#相同原读上的完整比较)。第一条还需要先前的 Paddle 档案与原读。第二条另需 `text-readers` 和两份 `checked`，并使用仓库中的邻词标记。最后一条只用两份 `repair`。三个步骤均只用 CPU，输出到 `$root/repair-audit`。

```bash
python scripts/audit_repair_mini.py --stage archive
python scripts/audit_repair_mini.py --stage positions
python scripts/audit_repair_mini.py --stage panels
```

## 听取支持原字的证据

[原字母的两个参照](records/2026-12-28-letter-veto.md)用来阻止字体估计造成的系统性误改。与上一节共用七种本机字体。单图入口先保护原定字体已处理的词。只有整词通过且同段没有两个不同拼写明确支持原字母才追加修改。`--single` 仍只生成一次。

```bash
python scripts/read_verified_font.py --model paddle18 --scope paragraph --single \
  --fonts /mnt/c/Windows/Fonts data/benchmarks/mini_suite/crops/chaos_076_s1.png
python scripts/read_verified_font.py --model paddle16 --scope paragraph \
  --fonts /mnt/c/Windows/Fonts data/benchmarks/mini_suite/crops/chaos_261_s0.png
```

JSON 中 `fixed` 是追加前的结果，`font_proposals` 包括候选位置、整词增益和支持原字母的其他位置，`font_edits` 是最后应用的改动。复算下面任何一行前先完成上节对应步骤。`fixed` 和 `live` 分别指控制短文的给定文字和真实生成条件。其余三项指历史段落、两份 mini 与拼写对调，输出到 `$root/letter-veto`。

```bash
python scripts/audit_letter_veto.py --fonts /mnt/c/Windows/Fonts --stage fixed
python scripts/audit_letter_veto.py --fonts /mnt/c/Windows/Fonts --stage live
python scripts/audit_letter_veto.py --fonts /mnt/c/Windows/Fonts --stage history
python scripts/audit_letter_veto.py --fonts /mnt/c/Windows/Fonts --stage mini
python scripts/audit_letter_veto.py --fonts /mnt/c/Windows/Fonts --stage crossed
```

## 颜色对整词复核的影响

[通道对照](records/2026-12-28-ink-channels.md)只改变给几何与整词检查的图像。先完成 `audit_paragraph_font.py --stage history`，再用下面的命令。输出在 `$root/ink-channels`。第二次只重算像素诊断和文字指标，逐项检查摘要。

```bash
python scripts/audit_ink_channels.py --font /mnt/c/Windows/Fonts/times.ttf
python scripts/audit_ink_channels.py --font /mnt/c/Windows/Fonts/times.ttf --cached
```

## 整词复核的端到端计时

[实际运行单图入口](../scripts/profile_ocr_repair.py)，对两种预算分别读图和生成，随后在同一请求内做几何检查和整词验证。和[单字模板计时](#两个字形步骤各花多长时间)使用相同的 24 个段落、顺序与同步。先完成 `repair-lock`。每款模型共 96 次计时，另预热两次。每次核对原读、段落起点、几何输出和最终转录。最后一段 `word_s` 包括模板提议、整词比较与重新编码。需在同一张空闲卡上分别执行。加 `--plan` 检查配置，加 `--cached` 只重算计时表。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/profile_ocr_repair.py --font /mnt/c/Windows/Fonts/times.ttf --model paddle18 --output "$root/time-repair-paddle18.csv"
python scripts/profile_ocr_repair.py --font /mnt/c/Windows/Fonts/times.ttf --model paddle16 --output "$root/time-repair-paddle16.csv"
python scripts/profile_ocr_repair.py --font /mnt/c/Windows/Fonts/times.ttf --model ovis --output "$root/time-repair-ovis.csv"
```

## 各批次的整词复核表

[各批配对和统计范围](records/2026-12-28-all-mini.md)沿用本地清单。先完成 `audit_word_fits.py --stage history` 和上文的 `score_checked.py`，再从历史输出分别重算单次生成、联合起点的正文指标。

```bash
python scripts/score_repair_history.py --root "$root" --output "$root/repair-history"
```

只有正文改变。历史汇总中的 `pp6_forwards` 在联合版留空。历史候选日志不足以恢复实际执行次数。该列的零表示单次生成版不使用 PP6。

仅凭随附的汇总即可重建整张表，无需加载模型。先完成上面的 `summarize_checked.py` 得到前一版逐项表。第一条默认用随附的汇总，第二条使用本机各小节实测输出。若本机新跑，`checked-table.csv` 也需由那些新汇总生成。

```bash
python scripts/summarize_repair.py --output "$root/repair-table.csv"
python scripts/summarize_repair.py --source "$root" --from-runs --output "$root/repair-local.csv"
```

主 CSV 含三款模型每个任务的原读、旧方法、复核前后成绩、单模型正文结果和配对统计。其他批次的非正文请求未增加字形步骤，多余的单次生成列留空。

相对于仓库上轮、固定复核与修订版重新比较主方案。先完成 `compare_checked_history.py` 和 `repair-lock`。这一步核对原读和已有各版本端点，保留各族与 81 项整体校正。

```bash
python scripts/compare_repair_priors.py --root "$root" --output "$root/repair-priors.csv"
```

## 同一整词检查下更换起点

[六种起始文本](records/2026-12-28-equal-review.md)包括按行连接的纯 PP6、投票后的纯 PP6、向原始 VLM 移入两种 PP6 提议，以及原 VLM 与联合读法。前两条要求 `text-readers` 和对应的 `repair-lock`、`repair-dev`。最后一条要求 `repeated-spelling` 以及 `audit_word_fits.py --stage crossed`。全部复用读取到的转录，使用 CPU 进行像素比较。

```bash
python scripts/compare_equal_review.py --font /mnt/c/Windows/Fonts/times.ttf --stage lock
python scripts/compare_equal_review.py --font /mnt/c/Windows/Fonts/times.ttf --stage dev
python scripts/compare_equal_review.py --font /mnt/c/Windows/Fonts/times.ttf --stage crossed
```

结果在 `$root/equal-review` 的对应子目录。清单内的 `scores.csv` 用已经做过整词检查的各项对照为参考，`method` 的 original 指原读后做整词检查，checked 指联合转录后做同一检查。两项都保留了各自的 `source` 分数。

## 固定两个位置，只改变红蓝通道

[通道对照](records/2026-12-28-channel-effects.md)需要原图、词框锁定文件、上一节使用的 `repeated-spelling` 转录。运行时每页共 24 种图，比较两个位置的首次分歧 ID。每款模型只加载一次。可用 `--plan` 核验四张原始拼写图和各款分词器，再用 `--cached` 重建所有输入、验证摘要并重新汇总。RGB 的读数独立重复，保留和 `spelling-history` 对照的条件。

```bash
python scripts/probe_channel_effects.py --plan
python scripts/probe_channel_effects.py
python scripts/probe_channel_effects.py --cached
```

## 只有整词宽度说得通才接受换字

[额外的宽度检验](records/2026-12-28-advance.md)只针对段落。在原来的整词检查上固定已改过的词。第一条从原图开始，去掉 `--single` 可以使用联合读法。之后的诊断只复用之前保存的文本和图片。先跑同名阶段的 `audit_word_fits.py`。短文对只依赖 `probe_printed_pairs.py`，其中 `fixed` 需要给定文字，`live` 需要三个模型的单次原生生成。每项复算都保留额外的变形对照，正式入口只算主要条件。

```bash
python scripts/read_advance.py --font /mnt/c/Windows/Fonts/times.ttf --model paddle18 --single data/benchmarks/mini_suite/crops/chaos_445_s1.png
python scripts/audit_advance.py --font /mnt/c/Windows/Fonts/times.ttf --stage history
python scripts/audit_advance.py --font /mnt/c/Windows/Fonts/times.ttf --stage mini
python scripts/audit_advance.py --font /mnt/c/Windows/Fonts/times.ttf --stage crossed
python scripts/audit_advance.py --font /mnt/c/Windows/Fonts/times.ttf --stage fixed
python scripts/audit_advance.py --font /mnt/c/Windows/Fonts/times.ttf --stage live
```

新输出在 `runs/evidence/advance-check`。目标区块以外根据有全文标注的编辑数核对。各控制输出同样接受编码往返和长度检查，改变水平步长或只改变字形的实验也用同一机制拒绝失效候选。

## 保持字形不变，移动同一词里的其他字母

[位置与字形的分离](records/2026-12-28-neighbor-spacing.md)只需要 `probe_printed_pairs.py --plan` 生成的短文对，无需先跑它的自由生成。默认使用 CPU。三次运行保持相同的线程数和环境，`--cached` 会检查每个试验的输入、像素、词元和输出。每个输入图像给模型一次真实前缀。

```bash
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python scripts/probe_neighbor_spacing.py --fonts /mnt/c/Windows/Fonts --plan
python scripts/probe_neighbor_spacing.py --fonts /mnt/c/Windows/Fonts
python scripts/probe_neighbor_spacing.py --fonts /mnt/c/Windows/Fonts --cached
```

结果保存在 `$root/neighbor-spacing`。逐段、字体、渲染和模型记入 `trials.csv`。`effects.csv` 对重复渲染按段求平均，`primary=True` 标出 6 项主要比较。

## 先配准整词，再比较字母替换的证据

[词图配准](records/2026-12-28-registration.md)需要本机两种字体，按次序传入 Times New Roman 和 Latin Modern Roman 10。第二种字体文件的 SHA-256 为 `1aa18cfefa58132c52ce5de70db1fd1154201c19cd2b2cdaffba4906a33e6852`。更换字体会改变判读，需要独立输出目录。先查 `kpsewhich lmroman10-regular.otf` 的位置。此机使用 TinyTeX 的默认安装。给定段落时第一条只调用 VLM 一次，第二条从联合复核起点直接做配准，第三条包括原来的全部字母检查。`--scope line`、`--scope formula`、`--scope table` 沿用上一版的任务处理，无需字体。

```bash
face=/mnt/c/Windows/Fonts/times.ttf
latin=$HOME/.TinyTeX/texmf-dist/fonts/opentype/public/lm/lmroman10-regular.otf
page=data/benchmarks/mini_suite/crops/chaos_460_s0.png
python scripts/read_registered.py --font "$face" --alternative "$latin" --model paddle18 --single "$page"
python scripts/read_registered.py --font "$face" --alternative "$latin" --model paddle18 --standalone "$page"
python scripts/read_registered.py --font "$face" --alternative "$latin" --model paddle18 "$page"
python scripts/audit_registered.py --font "$face" --alternative "$latin" --stage history
python scripts/audit_registered.py --font "$face" --alternative "$latin" --stage mini
python scripts/audit_registered.py --font "$face" --alternative "$latin" --stage crossed
python scripts/audit_registered.py --font "$face" --alternative "$latin" --stage fixed
python scripts/audit_registered.py --font "$face" --alternative "$latin" --stage live
```

批处理先完成 `audit_advance.py` 的相应阶段。它按图片、起始转录、字体及实现的摘要保留可复算的图像测量。`--cached` 要求每条测量都存在，再运行改字、计分、分组比较并核对依赖。`$root/registered` 下所有 `standalone` 增量均相对未加字形检查的对应起点。其余的基准都是 `advance`。

## 对两份完整 mini 复算配准

[从图像批处理](records/2026-12-28-registered-mini.md)只要求模型、两种字体、两份原始清单及上游计分依赖。默认输出 `$root/registered-lock` 和 `$root/registered-dev`。下列两条推理命令分别读取 375 和 391 张图，生成两种预算的完整指标、排除重叠文档后的指标和位置核对结果。已有 `checked-direct` 或 `checked-dev` 的 GPU 运行时，可给相应命令追加 `--from-checked "$root/checked-direct"` 或 `--from-checked "$root/checked-dev"`。这样仍会从原像素重算配准。复算同一次运行时保留原来的参数，增加 `--cached`。

```bash
face=/mnt/c/Windows/Fonts/times.ttf
latin=$HOME/.TinyTeX/texmf-dist/fonts/opentype/public/lm/lmroman10-regular.otf
python scripts/benchmark_registered_mini.py --font "$face" --alternative "$latin" --split lock --plan
python scripts/benchmark_registered_mini.py --font "$face" --alternative "$latin" --split lock
python scripts/benchmark_registered_mini.py --font "$face" --alternative "$latin" --split dev
```

配准用时和上一轮使用同一批 24 张原图。每种起点做一次预热，每张计两次，单卡独占。下列命令分别将原模型单次生成或联合复核、之前的字母步骤和本次配准拆开计时，再比对每一阶段的文本。计时不复用以前运行的识别输出。参数 `--plan` 可只检查选图、运行条件和权重，`--cached` 可只复算计时指标。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/profile_registered.py --font "$face" --alternative "$latin" --model paddle18 --output "$root/time-registered-paddle18.csv"
python scripts/profile_registered.py --font "$face" --alternative "$latin" --model paddle16 --output "$root/time-registered-paddle16.csv"
python scripts/profile_registered.py --font "$face" --alternative "$latin" --model ovis --output "$root/time-registered-ovis.csv"
```

## 撤回能由排版解释的整词改动

[残差检查](records/2026-12-28-word-residual.md)在已经配准的两个字样上去掉共有的成像差异。单图入口包含完整转录，单次模式 `--single` 不需要 PP6。批量复核需要前面同名的 `audit_registered.py` 输出。前两种字体只供复核，以下第三种字体只用于生成一部分新测试图片。

```bash
face=/mnt/c/Windows/Fonts/times.ttf
latin=$HOME/.TinyTeX/texmf-dist/fonts/opentype/public/lm/lmroman10-regular.otf
unseen=/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf
page=data/benchmarks/mini_suite/crops/chaos_460_s0.png
python scripts/read_word_residual.py --font "$face" --alternative "$latin" --model paddle18 --single "$page"
python scripts/read_word_residual.py --font "$face" --alternative "$latin" --model paddle18 "$page"
python scripts/audit_word_residual.py --font "$face" --alternative "$latin" --stage history
python scripts/audit_word_residual.py --font "$face" --alternative "$latin" --stage mini
python scripts/audit_word_residual.py --font "$face" --alternative "$latin" --stage crossed
python scripts/audit_word_residual.py --font "$face" --alternative "$latin" --stage fixed
python scripts/audit_word_residual.py --font "$face" --alternative "$latin" --stage live
```

`$root/word-residual` 中 `source` 是识别器起点，`before` 是词宽检查，`registered` 是配准，`residual` 是保留残差支持的配准改字。比较纯 PP6、两种简单转抄及两种主起点时，同一候选检查须用于所有六条路径。以下命令另需同一分组的 `compare_equal_review.py` 输出，结果保存在 `$root/residual-sources`。重算已生成的图像测量或已检查的文字，可用 `--cached` 禁止获取新观测。

```bash
python scripts/compare_residual_sources.py --font "$face" --alternative "$latin" --stage crossed
python scripts/compare_residual_sources.py --font "$face" --alternative "$latin" --stage lock
python scripts/compare_residual_sources.py --font "$face" --alternative "$latin" --stage dev
```

## 目标行相同，只换周围文段

[新词与画布条件](records/2026-12-28-print-context.md)先用 `--plan` 固定 480 张测试图。之后每次只用一款原模型单次生成。三次推理完成后，用最后一条命令核对图片与运行条件，再按 24 组句子汇总，记录每个阶段的全文错误及局部读数。输出在 `$root/print-context`。

```bash
python scripts/probe_print_context.py --font "$face" --alternative "$latin" --unseen "$unseen" --plan
python scripts/probe_print_context.py --font "$face" --alternative "$latin" --unseen "$unseen" --model paddle18
python scripts/probe_print_context.py --font "$face" --alternative "$latin" --unseen "$unseen" --model paddle16
python scripts/probe_print_context.py --font "$face" --alternative "$latin" --unseen "$unseen" --model ovis
python scripts/probe_print_context.py --font "$face" --alternative "$latin" --unseen "$unseen" --cached
```

## 额外空隙偏向较宽字母还是非常见拼写

[32 个词的方向检验](records/2026-12-28-spacing-direction.md)使用两种字体渲染，逐字节核验移位。与最早的字距试验相同，在 CPU 上使用四个计算线程。读取首次分歧、词尾概率和带前缀生成，结果在 `$root/spacing-direction`。

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
python scripts/probe_spacing_direction.py --font "$face" --second "$unseen" --plan
python scripts/probe_spacing_direction.py --font "$face" --second "$unseen"
python scripts/probe_spacing_direction.py --font "$face" --second "$unseen" --cached
```

## 同页例字与前后两端的内容

## 字形复核的两个起点

[检查整段的全部改字](records/2026-12-28-print-support.md)需要前面两个局部参照字体。前四个批量评测从残差版本对应阶段读取起点，最后一个读取 `print-context`。输出在 `$root/print-support`。所有评分入口可用 `--cached` 要求复用已记录的图像测量。三款模型的单图调用方式相同，`--single` 不加载 PP6。

```bash
face=/mnt/c/Windows/Fonts/times.ttf
latin=$HOME/.TinyTeX/texmf-dist/fonts/opentype/public/lm/lmroman10-regular.otf
page=data/benchmarks/mini_suite/crops/chaos_470_s0.png
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
python scripts/read_print_support.py --model paddle18 --font "$face" --alternative "$latin" --single "$page"
python scripts/read_print_support.py --model paddle18 --font "$face" --alternative "$latin" "$page"
python scripts/audit_print_support.py --font "$face" --alternative "$latin" --stage history
python scripts/audit_print_support.py --font "$face" --alternative "$latin" --stage crossed
python scripts/audit_print_support.py --font "$face" --alternative "$latin" --stage fixed
python scripts/audit_print_support.py --font "$face" --alternative "$latin" --stage live
python scripts/audit_print_support.py --font "$face" --alternative "$latin" --stage context
```

[两份完整小集](records/2026-12-28-mini.md)使用此前的 `benchmark_checked_mini.py` 两次运行、`compare_text_readers.py` 两份逐行结果、`audit_word_residual.py --stage mini` 以及从相应分组的 `--from-checked` 生成的 `benchmark_registered_mini.py` 结果。原始计分时使用相同机器上的配置、环境变量和运行路径。单图使用[段落两端保护](records/2026-12-28-text-retention.md)时，额外逐行检查只在出现所列情况时执行。批量脚本从逐行结果取文字，按实际需要读取的行数加入额外调用数。简表也能从仓库保存的 180 行完整分数生成，不需要模型或数据集。

```bash
python scripts/read_text_retention.py --model paddle16 --font "$face" --alternative "$latin" "$page"
python scripts/audit_final_mini.py --font "$face" --alternative "$latin"
python scripts/audit_final_mini.py --font "$face" --alternative "$latin" --cached
python scripts/report_final_mini.py --scores docs/records/evidence/final-audit-scores.csv
```

最后一条命令在本地生成 `$root/final-mini.csv` 与 `$root/final-mini.md`。CSV 保留原始量纲、原读、联合复核起点、两个版本和可选保护。净收益 `gain` 一律正值表示改善。逐段落比较共 156 项在每份清单内一起校正，位置比较每份清单 24 项一起校正。单个版本的 30 项完整分数另行校正。每个版本的校正范围都没有包含历史上试过的全部规则。

## 在新拼写和两种新字体上复测

[印刷下文的影响](records/2026-12-28-print-transfer.md)与同页规则的复测都有保留原文、改字计数和全文误差。仅生成阶段读取 Palatino Linotype 及 Tahoma。核验程序会重画图片比对输入，识别器从头到尾使用两个旧参照字体。运行顺序同画布试验。

```bash
faces=/mnt/c/Windows/Fonts
python scripts/probe_print_transfer.py --font "$face" --alternative "$latin" --fonts "$faces" --plan
python scripts/probe_print_transfer.py --font "$face" --alternative "$latin" --fonts "$faces" --model paddle18
python scripts/probe_print_transfer.py --font "$face" --alternative "$latin" --fonts "$faces" --model paddle16
python scripts/probe_print_transfer.py --font "$face" --alternative "$latin" --fonts "$faces" --model ovis
python scripts/probe_print_transfer.py --font "$face" --alternative "$latin" --fonts "$faces" --cached
```

[前文分词](records/2026-12-28-history-recode.md)用 `print-transfer` 的四种重复拼写图片和 `repeated-spelling` 的图像、载体转录。实现先在 CPU 上核对可以配对的 token。接着在冻结模型上读取候选词概率，交换已经写过的位置，生成下一个词。生成答案不接收第二处的任何字母。对所有模型同时校正 54 项比较。

```bash
python scripts/probe_history_recode.py --fonts "$faces" --plan
python scripts/probe_history_recode.py --fonts "$faces"
python scripts/probe_history_recode.py --fonts "$faces" --cached
```

[同时移动两处的分词边界](records/2026-12-28-token-reuse.md)使用同一组图像与载体前文。它只需要生成好的图片、`repeated-spelling` 已有的起点和本机权重。使用 CPU 计算，默认在 `token-reuse` 存放结果。两种切法的第二处前缀相同时复用同一组 logits。空交换、全交换、两个版本的联合交换直接比较完整词表。汇总表为 `audit.csv`、`effects.csv`、`cells.csv`。

```bash
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=3
python scripts/probe_token_reuse.py --fonts "$faces" --plan
python scripts/probe_token_reuse.py --fonts "$faces"
python scripts/probe_token_reuse.py --fonts "$faces" --cached
```

## 在一次分词决定中分离前文切分位置和拼写

[设计和六项检验](records/2026-12-28-token-binding.md)。沿用上面的真实段落和新字体图。切法只动分歧 ID 之前的两个 token。每个位置 64 种组合，分两处和两种查询。预检和正式读数都无需正确的整段转录，前文、位置及两种候选在实验中给定。主结果不用于调整模型输出。CPU 环境使用 3 个线程。

```bash
python scripts/probe_token_binding.py --fonts /mnt/c/Windows/Fonts --plan
python scripts/probe_token_binding.py --fonts /mnt/c/Windows/Fonts
python scripts/probe_token_binding.py --fonts /mnt/c/Windows/Fonts --cached
```

## 不给候选与词框复读后一次出现的词

[重复词干预](records/2026-12-28-repeated-words.md)只用 VLM 的原稿和图像。单图从图像开始。评测先准备 `checked-direct`、`checked-dev`、`repeated-spelling`、`print-transfer` 的转录和运行依据。只复用其中的原读。评测时，真实转录在 GPU 生成，CPU 按原稿依次重读下一词。先前拼写的位置来自无标注的原稿。另把被屏蔽的键清零、值改成常数，核对当前完整词表输出逐项相同。对照与屏蔽验证仅在批量实验里执行。

```bash
faces=/mnt/c/Windows/Fonts
page=data/benchmarks/mini_suite/crops/chaos_370_s0.png
python scripts/read_repeated_words.py --model paddle18 "$page"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
python scripts/benchmark_repeated_words.py --fonts "$faces" --stage blocks --plan
python scripts/benchmark_repeated_words.py --fonts "$faces" --stage blocks
python scripts/benchmark_repeated_words.py --fonts "$faces" --stage blocks --cached
python scripts/benchmark_repeated_words.py --fonts "$faces" --stage type --plan
python scripts/benchmark_repeated_words.py --fonts "$faces" --stage type
python scripts/benchmark_repeated_words.py --fonts "$faces" --stage type --cached
python scripts/benchmark_repeated_words.py --fonts "$faces" --stage lock --plan
python scripts/benchmark_repeated_words.py --fonts "$faces" --stage lock
python scripts/benchmark_repeated_words.py --fonts "$faces" --stage lock --cached
python scripts/benchmark_repeated_words.py --fonts "$faces" --stage dev --plan
python scripts/benchmark_repeated_words.py --fonts "$faces" --stage dev
python scripts/benchmark_repeated_words.py --fonts "$faces" --stage dev --cached
```

## 比较相同写法对公式和行内上下标的影响

见[写法对照](records/2026-12-28-notation.md)。需要 final-audit、现有三批 CDM 的评分文件及其输入记录，以及 legacy 和 docs 现有模型输出。历史合集增补了方法，较新的运行配置由 priority-archive 校验，原转录和清单必须仍与 CDM 记录一致。完整分数使用[同一排版环境](records/2026-12-27-cdm.md)和字体。纯字符串重放无需启动排版器，可以不用 `--font` 和 `--render`，请指定另一个输出目录。

```bash
python scripts/score_ocr_notation.py --render --font /mnt/c/Windows/Fonts/simkai.ttf
python scripts/score_ocr_notation.py --render --font /mnt/c/Windows/Fonts/simkai.ttf --cached
```

## 看过回退后的补充检查

[同一表中多次出现的符号变化](records/2026-12-28-table-markers.md)和[两份清单加保护规则的比较](records/2026-12-28-optional.md)。先生成 final-audit 和既有表格读数。在同一比较里同时转写原读和提议。主结果不改写。以下命令取出新增判断和不改输出格式的版本。后两条分别取保留上下标的版本和同一段落的原始写法。

```bash
python scripts/audit_table_markers.py
python scripts/audit_optional_mini.py
python scripts/read_table_markers.py --model paddle16 data/benchmarks/mini_suite/crops/real5_jiaocaineedrop_jiaocai_needrop_en_1826_table1.png
python scripts/read_reviewed_ocr.py --scope formula --model ovis data/benchmarks/mini_suite/crops/omnidoc_docstructbench_enbook-zlib-o.O-19091739.pdf_181_formula0.png
python scripts/read_reviewed_ocr.py --scope paragraph --model ovis --output retain --font /mnt/c/Windows/Fonts/times.ttf --alternative /home/yogurts/.TinyTeX/texmf-dist/fonts/opentype/public/lm/lmroman10-regular.otf data/benchmarks/mini_suite/crops/omnidoc_book_zh_CNASGL082006_extracted_page_50_text0.png
python scripts/read_reviewed_ocr.py --scope paragraph --model ovis --output native --font /mnt/c/Windows/Fonts/times.ttf --alternative /home/yogurts/.TinyTeX/texmf-dist/fonts/opentype/public/lm/lmroman10-regular.otf data/benchmarks/mini_suite/crops/omnidoc_book_zh_CNASGL082006_extracted_page_50_text0.png
```

## 两种改字预算的实测代价

使用相同的 24 幅完整段落，每种起点预热一次，每个请求重复两次。以下三条只在同一块显卡独占时运行。每次实时生成和改字，同步后记录到起始转录、到残差检查和到最后同页核对的时间。对照 `final-audit` 记录的四个文本摘要，逐次比对。此项不包括段落两端保护。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/profile_print_support.py --font "$face" --alternative "$latin" --model paddle18 --output "$root/time-support-paddle18.csv"
python scripts/profile_print_support.py --font "$face" --alternative "$latin" --model paddle16 --output "$root/time-support-paddle16.csv"
python scripts/profile_print_support.py --font "$face" --alternative "$latin" --model ovis --output "$root/time-support-ovis.csv"
```

### 浏览两份 mini 的差值与区间

前面的 `line-overview` 与 `doc-overview` 汇总文件可以和本次结果合并。以下命令分别生成包含历史对照的完整视图与只读仓库内汇总分数的小集视图。直接打开结果即可。完整视图里选 CHAOS-Bench 默认展示原 375 张里的对应区块，再选开发批次能核对 391 图里的区块。分数与满分数使用不同分母，区块中所有目标都出现才记一次满分。

```bash
python scripts/explore_evidence.py --native "$root/line-overview.csv" "$root/doc-overview.csv" "$root/final-audit/panels.csv" --votes "$root/vote-test.csv" "$root/word-totals.csv" --cdm docs/records/evidence/cdm.csv --output "$root/index-full.html"
python scripts/explore_evidence.py --native docs/records/evidence/final-audit-panels.csv --output "$root/index-mini.html"
```

## 再用其他字体核对

[四款参照字体的判断](records/2026-12-28-font-check.md)仅改变英文段落内的字母替换，输入图片不需要文字框或拼写提示。前五组批量回放使用上一轮 `print-support`，第六组用 `print-transfer`，第七组用本节的新图。批量输出位于 `$root/font-check`。末行可对任一阶段加 `--cached`。新图的两种字体只供渲染。

```bash
faces=/mnt/c/Windows/Fonts
face=/mnt/c/Windows/Fonts/times.ttf
latin=$HOME/.TinyTeX/texmf-dist/fonts/opentype/public/lm/lmroman10-regular.otf
page=data/benchmarks/mini_suite/crops/chaos_470_s0.png
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
python scripts/read_font_check.py --model paddle18 --references "$face" "$latin" "$faces/georgia.ttf" "$faces/arial.ttf" --single "$page"
python scripts/read_font_check.py --model paddle18 --references "$face" "$latin" "$faces/georgia.ttf" "$faces/arial.ttf" "$page"
python scripts/probe_extra_print.py --font "$face" --alternative "$latin" --fonts "$faces" --plan
python scripts/probe_extra_print.py --font "$face" --alternative "$latin" --fonts "$faces" --model paddle18
python scripts/probe_extra_print.py --font "$face" --alternative "$latin" --fonts "$faces" --model paddle16
python scripts/probe_extra_print.py --font "$face" --alternative "$latin" --fonts "$faces" --model ovis
python scripts/probe_extra_print.py --font "$face" --alternative "$latin" --fonts "$faces" --cached
python scripts/audit_font_check.py --references "$face" "$latin" "$faces/georgia.ttf" "$faces/arial.ttf" --stage history
python scripts/audit_font_check.py --references "$face" "$latin" "$faces/georgia.ttf" "$faces/arial.ttf" --stage crossed
python scripts/audit_font_check.py --references "$face" "$latin" "$faces/georgia.ttf" "$faces/arial.ttf" --stage fixed
python scripts/audit_font_check.py --references "$face" "$latin" "$faces/georgia.ttf" "$faces/arial.ttf" --stage live
python scripts/audit_font_check.py --references "$face" "$latin" "$faces/georgia.ttf" "$faces/arial.ttf" --stage context
python scripts/audit_font_check.py --references "$face" "$latin" "$faces/georgia.ttf" "$faces/arial.ttf" --stage transfer
python scripts/audit_font_check.py --references "$face" "$latin" "$faces/georgia.ttf" "$faces/arial.ttf" --stage extra
python scripts/audit_font_check.py --references "$face" "$latin" "$faces/georgia.ttf" "$faces/arial.ttf" --stage extra --cached
```

在相同条件下复核两份 mini 的全部原始与去重指标。依赖前述 `final-audit` 及四款参照字体的历史回放。

```bash
python scripts/audit_font_mini.py --references "$face" "$latin" "$faces/georgia.ttf" "$faces/arial.ttf"
python scripts/audit_font_mini.py --references "$face" "$latin" "$faces/georgia.ttf" "$faces/arial.ttf" --cached
```

## 让同页强证据优先

[动机和阈值](records/2026-12-28-page-witness.md)。依赖完整的 `font-check` 对照和此前保存的字形证据。不受新判断影响的段落沿用已核对的字符串。单图命令从原图出发，不依赖任何评分缓存。

```bash
faces=/mnt/c/Windows/Fonts
face=/mnt/c/Windows/Fonts/times.ttf
latin=$HOME/.TinyTeX/texmf-dist/fonts/opentype/public/lm/lmroman10-regular.otf
page=data/benchmarks/mini_suite/crops/chaos_174_s0.png
python scripts/read_page_witness.py --model paddle18 --references "$face" "$latin" "$faces/georgia.ttf" "$faces/arial.ttf" --single "$page"
python scripts/read_page_witness.py --model paddle18 --references "$face" "$latin" "$faces/georgia.ttf" "$faces/arial.ttf" "$page"
python scripts/audit_page_witness.py --references "$face" "$latin" "$faces/georgia.ttf" "$faces/arial.ttf" --stage previous
python scripts/audit_page_witness.py --references "$face" "$latin" "$faces/georgia.ttf" "$faces/arial.ttf" --stage transfer
python scripts/audit_page_witness.py --references "$face" "$latin" "$faces/georgia.ttf" "$faces/arial.ttf" --stage extra
```

## 同画布内的周期条纹

[频谱抑制和等能量对照](records/2026-12-28-periodic.md)使用 `checked-direct`、`checked-dev` 的原始转录，加上 `docs` 下已有的 4 份正文清单及原读。只重新读取图像筛选通过的段落。单图只用一个视图。批量每张触发图含原读在内共六个视图。汇总见 `$root/periodic`，图像诊断和分项文本错误在 `details.csv`。

```bash
python scripts/benchmark_periodic_text.py --plan
python scripts/benchmark_periodic_text.py --model paddle18
python scripts/benchmark_periodic_text.py --model paddle16
python scripts/benchmark_periodic_text.py --model ovis
python scripts/benchmark_periodic_text.py --cached
```

## 把检索作用拆到前两个 ID 与后续状态

[分解方法与检验项目](records/2026-12-28-cue-routes.md)。依赖已经运行的 `token-binding`。使用完全相同的模型配置、设备、精度和线程数，逐张复核旧端点并补齐新组合。每个模型的缓存独立，最后运行汇总，文件位于 `$root/cue-routes`。

```bash
faces=/mnt/c/Windows/Fonts
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
python scripts/probe_cue_routes.py --fonts "$faces" --plan
python scripts/probe_cue_routes.py --fonts "$faces" --model paddle18
python scripts/probe_cue_routes.py --fonts "$faces" --model paddle16
python scripts/probe_cue_routes.py --fonts "$faces" --model ovis
python scripts/probe_cue_routes.py --fonts "$faces" --cached
```

## 在空白画布上预选一个键值组

[问题、选择与检验](records/2026-12-28-cache-groups.md)。定位阶段只使用原生提示、空白图和 32 对新造词，输出每款的全部排序与唯一选择，按零起始的层号和该层内键值组号记作 `层号.组号`。两阶段都使用同一 CPU 环境。在开始第二阶段之前准备好 `repeated-spelling`、`print-transfer`、`print-extra` 图像与清单，以及用于还原真实段落共同前文的既有转录。第二阶段独立复核第一阶段的读数、排序和选择。

```bash
faces=/mnt/c/Windows/Fonts
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
python scripts/probe_cache_groups.py --plan
python scripts/probe_cache_groups.py
python scripts/probe_cache_groups.py --cached
python scripts/probe_group_transfer.py --fonts "$faces" --plan
python scripts/probe_group_transfer.py --fonts "$faces" --model paddle18
python scripts/probe_group_transfer.py --fonts "$faces" --model paddle16
python scripts/probe_group_transfer.py --fonts "$faces" --model ovis
python scripts/probe_group_transfer.py --fonts "$faces" --cached
```

结果分别在 `$root/cache-groups` 与 `$root/group-transfer`。对每款，原文 17 页、旧造句 20 组 40 图样、新造句 17 组 34 图样可用。每个图样均有 OO、OX、XO、XX 四种情况。同组两字体的输出来自同一个句子。

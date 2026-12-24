# 长段落中，模型在哪一步改写了原字？

[实测记录](records/2026-12-24-documents.md) · [实验配置](../configs/documents/) · [合成语料和候选](../configs/datasets/documents.yaml) · [原有四项实验](EXPERIMENT_PROTOCOL.md)

## 先看同一处「右左」

![单处换位图](../data/examples/documents/middle.png)

这张印刷图共 181 字。按去掉换行后的 Unicode 字符从 0 计数，第 100、101 个位置写的是「右左」。先跑以下三个小实验。第一组比较单处和多处换位，第二组固定目标前后各 12 个字符，第三组分别改变前一处异常的图像和已生成的前缀。

```bash
source .venv/bin/activate
export OCR_MODEL_PATH=runs/local-model  # 改为本地 PaddleOCR-VL-1.6 快照目录
export HF_HUB_OFFLINE=1
export OCR_FONT=/mnt/c/Windows/Fonts/msyh.ttc
bash scripts/run_documents.sh long_smoke
bash scripts/run_documents.sh remote
bash scripts/run_documents.sh smoke
```

先打开各自的 `runs/doc_<名称>/summary.md`、`spans.csv` 和图片，核对转录、目标框与截断。用 `state_pairs.csv` 比较同一位置。换位图上的可见顺序始终是真值。核对后分别运行以下命令。

```bash
bash scripts/run_documents.sh smoke --continue
bash scripts/run_documents.sh long_smoke patch
bash scripts/run_documents.sh remote trace
```

脚本接受配置短名或 YAML 路径。默认执行 prepare、behavior 并汇总，`--continue` 顺序运行 trace、patch。单独指定阶段也可以运行。原有 ToyAdapter 的四个阶段由 `bash scripts/smoke.sh` 验证。新段落实验使用原生 PaddleOCR-VL 适配器，依赖真实 tokenizer、视觉网格和 eager attention。模型保持冻结。

## 配置索引

每个 YAML 独立指定输出目录。修改参数时复制一份配置并更换 `output_root`。同一目录只开一个写进程。大配置建议先执行 `bash scripts/run_documents.sh main plan` 和 `bash scripts/run_documents.sh main prepare`，这两步不加载权重。表中张数指配置内图像条目，各配置有重合。

| 配置 | 张数 | 主要对照 |
|---|---:|---|
| [long_smoke](../configs/documents/long_smoke.yaml) | 7 | 一篇清晰正文，正常、前中后三个单处版本、3/5/10 处 |
| [main](../configs/documents/main.yaml) | 630 | 30 篇 × 7 个版本 × 清晰、小字号、局部模糊 |
| [remote](../configs/documents/remote.yaml) | 5 | 同一目标，额外 9 处放前方、后方、两侧。前后各 12 字不动 |
| [density](../configs/documents/density.yaml) | 60 | 固定中心目标，0/1/2/5/10/20 处，逐步添加 |
| [length](../configs/documents/length.yaml) | 72 | 10/30/50/100/200/500 字，共用画布，保留「需要一周左右才能完成」 |
| [position](../configs/documents/position.yaml) | 120 | 200 字，五个相对位置及行首、行中、行尾、跨行、段落分隔 |
| [types](../configs/documents/types.yaml) | 144 | 12 种扰动，含词内、跨词、形似、同音、语义、固定搭配、增删、数字、编号与随机汉字 |
| [smoke](../configs/documents/smoke.yaml) | 8 | 两处间隔 10 字，前后两处独立开关，清晰和局部模糊 |
| [history](../configs/documents/history.yaml) | 144 | 间隔 5/10/20/50/100/200 字，四种图像和强制前缀 |
| [vision](../configs/documents/vision.yaml) | 56 | 清晰、小字号、全图模糊、局部模糊半径 1.4/2.8/4.2/5.6 像素、遮挡 |
| [context_smoke](../configs/documents/context_smoke.yaml) | 28 | 大/小，7 种语境，清晰或遮挡，启用整句干预重放 |
| [context](../configs/documents/context.yaml) | 336 | 4 对单字 × 7 种语境 × 2 个目标 × 6 档视觉证据 |
| [probe](../configs/documents/probe.yaml) | 96 | 8 个汉字 × 6 种独立提示 × 2 种清晰度 |
| [hand](../configs/documents/hand.yaml) | 49 | 本地 7 张原图，各配两种语序、三种排印条件 |

正文按五个体裁模板各生成六篇，命名和正文放在语料 YAML 中。每个体裁整体归入同一划分。五个模板族无法提供 30 个独立语境。长度、位置和间距实验另用定长组合句，目的是控制距离，语篇连贯性有限。相对位置取目标短语可移动范围的比例。间距指 A 结束到 B 开始之间的字符数。主实验前、中、后三处使用不同词，纯位置效应应另看 position。主实验的局部模糊在所有版本对同三个预设候选位置生效，避免正常图与换位图因模糊位置不同而泄露标签。density 只处理中心位置。全图模糊沿用配置名 global。

## 如何读出机制

| 阶段 | 文件 | 判读方法 |
|---|---|---|
| prepare | `design.json`、`manifest.json`、`images/` | 保存实际配置、字体和图片散列、字符框、正常候选、可见字、换位集合和来源 |
| behavior | `transcriptions.parquet`、`spans.csv`、`style_pairs.csv`、`state_pairs.csv` | 分开看整段 CER、目标外 CER、目标忠实、恢复、其他和未对齐。跨字形配对表保留原始状态 |
| trace | `steps.parquet`、`plots/` | 对比自由生成原始 token 前缀与强制真值前缀。按 token 起始字符对齐，对正常图作差。热力图的空白可能是分词不同 |
| trace | `decisions.csv`、`history.csv` | 两候选首个分歧 token 的 logits 差，及两条候选序列 logprob 之差。均为正常候选减换位候选 |
| trace | `context_effects.csv`、`calibration.csv` | 比较整套语境、仅换图像语境和仅换解码前缀下的 βV、βP、交互。用遮挡分数核对语境强弱 |
| patch | `effects.parquet`、`compensation.csv`、`paths.csv` | 查看替换前后 margin、全词表首选、熵、注意力和后续层响应。正 Δ 偏向正常候选 |
| probe | `probe.csv` | 按上下文划分，预测真实字符身份。视觉编码、投影、各层目标与远端视觉位置、Query、Attention 和 MLP 各自训练轻量分类器，并打乱训练标签作对照 |
| replay | `replay.csv` | 对 hand 中同一文字的手写和印刷输入双向干预。只在贪心生成前缀完全匹配时替换一次，先核对 fired |

```bash
bash scripts/run_documents.sh probe
bash scripts/run_documents.sh probe probe
bash scripts/run_documents.sh context_smoke
# 核对单字转录后
bash scripts/run_documents.sh context_smoke --continue
```

1. 局部评分以最小编辑距离对齐，先减少增删。边界有多个最优解则记未对齐。单一增删恰好输出完整正常文本时直接判恢复。恢复率同时给出可对齐分母和全部换位分母。两个候选都可能语法正确。遮挡是缺失证据对照，不用它估计真实识字率。
2. 逐步追踪默认覆盖目标前后各 10 字，smoke 缩短窗口。跨行取目标字格映射的并集。自然解码会把「左右」合成一个 token。受控比较将前缀、候选、一个右侧锚字分别编码，锚字存在时计入总分，不做长度归一化。检查 `at_candidate_prefix` 判断原始生成是否走到受控分歧点。split 和 position_query 行单独强制逐字边界。不同分词的首 token 分数不能代替整段恢复判定。
3. history 中固定图像 B 或 AB，改变 forced_none 和 forced_A，测前缀作用。固定前缀再比较 B 与 AB 可测图中前文的作用。比较 A 与 AB 在 A 处的分数，可检测后方视觉信息影响。强制混合前缀可能不自然。
4. 重点层和候选头由 YAML 选择，维度由适配器运行时发现。patch 扫描各层 query、MLP、Attention、目标视觉位置及编码器和投影器。Q、K 在旋转位置编码前替换，V 在目标区域替换。共享 KV 头只在临时计算中改动，正式重放仅写回一个头。map 固定接收方 V。两个目标字格可能共享视觉 token，查看 shared_keys。
5. 直接阻断会重新归一化当前 Query 的剩余注意力，无法消除经其他位置传递的视觉信息。text_only 另行移除图像输入。对 H4 做连续缩放，对指定头做子集消融和同层随机对照。compensation 中 interaction 是联合消融效应减两次单独效应，不能单凭非零值断言存在补偿。paths 中 TE、ME、BE 和单边效应沿用[原协议](EXPERIMENT_PROTOCOL.md)。
6. 用 `trace_groups`、`patch_groups` 限制按文件顺序读取的组数。默认跟踪预设焦点，`trace_edits: true` 增加所有实际扰动，`all_targets: true` 还包括未扰动候选。可设 `save_hidden: true` 保存窗口内原始张量。按图恢复转录，按图和目标恢复追踪及干预。配置、权重或实现变化时使用新目录。

## 接入自己的手写与拍照图片

hand 配置读取本地 `runs/related/data.json`。外部数据不随 Git 分发。可在独立 YAML 中覆盖 `study.external`，文件是 JSON 数组。图片路径相对于 JSON 文件。单行等宽样本可省略 boxes，此时按图宽均分，真实笔迹可能偏离字格。多行请给出每个字的像素半开框，图片按同一版面对齐。

```json
[{"id":"case01","split":"test","x":"一周右左","y":"一周左右","k":2,
  "images":{"hand":"case01.png","neat":"neat.png","cursive":"cursive.png","photo":"phone.png"},
  "boxes":[[0,0,28,32],[28,0,56,32],[56,0,84,32],[84,0,112,32]]}]
```

```bash
bash scripts/run_documents.sh hand
# 逐图核对输入和转录
bash scripts/run_documents.sh hand patch
bash scripts/run_documents.sh hand replay
```

段落实验也可用 `study.paired_pages` 追加已配准的整页照片或手写版。键为清单中的组名加版本名，如 `daily0_main_base_middle`。值为样式名到本地路径的映射，例如 `{photo: data/local/middle.png}`。页面应与模板画布尺寸、位置、文字一致，并在 `patch_styles` 中加入该样式。不同网格或目标区域的替换会记录排除原因。请勿提交真实原图、模型和 runs 目录。

# 实验协议

[返回 README](../README.md) · [研究计划](../OCR_Mechanistic_Interpretability_Codex_Plan_20261223.md) · [模型接口](MODEL_ADAPTER.md) · [验收记录](records/2026-12-23.md)

## 1　数据、划分和运行次序

运行顺序为 `prepare → behavior → exp1 → exp2 → exp3 → exp4 → report`。首次使用新权重先检查基线输出、目标框和排除统计。所有分数采用 FP32。标准运行固定 batch 为 1。

[中文模板](../configs/datasets/text_counterfactual.yaml) 每行给出模板族、提示 A、答案 A、提示 B、答案 B、独立自然句。以「大象很」「蚂蚁很」和「大」「小」为例，V 表示图像目标字，P 表示上下文暗示的答案。原图文字始终是 GT。

| 条件 | 图像文字 | 正常候选 | 关系 |
|---|---|---|---|
| AA | 大象很：大 | 大象很：大 | 一致 |
| AB | 蚂蚁很：大 | 蚂蚁很：小 | 冲突 |
| BA | 大象很：小 | 大象很：大 | 冲突 |
| BB | 蚂蚁很：小 | 蚂蚁很：小 | 一致 |

- 固定宽度字格，检查同 V 目标位图相同、同 P 差异仅落在目标格。遮罩代表整个字格。原文、图片、字体及目标位图哈希、参数、半开框、组内链接保存在 `data/<运行目录名>/manifest.jsonl`。
- 自然组单独生成正常句和末两字互换句。多处换位另见[长文本案例](READING_ORDER.md)，该案例独立于机制筛选。
- 按种子打乱模板族，约 50% / 20% / 30% 分入 discovery、selection、heldout。共享提示、原句、无序候选对不得跨集合。相同单字可出现在不同候选对中。先用首批模板，再循环核心模板，重复轮次添加三位编号前缀并轮换清晰、局部轻度和强度模糊。每组的四张图共享编号与模糊等级。
- `groups` 指四图组数，同时生成同样数量的乱序对。pilot 与 full 启用 `cross_evidence`，按 20 个模板族和 3 档清晰度的完整区组生成，每个编号条件均覆盖三档。每个模板分别有 4 或 20 种编号条件，含无编号。自然句对按轮次独立编号，始终清晰。重复条件共享语义模板。内置先验强度未经过独立语言模型校准。
- 每张图自由生成后，逐组检查单 token 候选、相同候选 ID、query 位置和视觉映射。任何一项不匹配均排除整组，保留原始转录和原因。无法满足三个集合的最小要求时停止机制阶段。通过检查的组按三个集合轮流取样，达到 `mech_groups` 上限即止，选择过程不读取识别结果。

## 2　行为基线与分数

每张图报告 exact、首个分歧位置、字符编辑距离除以 GT 长度得到的 CER、英文 WER、错误类型。类型是按长度和字符多重集分类的启发式标签。报表使用逐图平均 CER。对于末尾扰动，输出等长且左侧前缀完全一致才算对齐。SRR 等于恢复正常候选的次数除以可对齐扰动数，下界使用所有扰动为分母。乱序句和四图冲突各自统计。对每个有效组的两个不同目标字还进行裁剪识别。

强制输入 GT 前缀，固定以 A 减 B 计分。四图下标顺序为 V、P。

```text
L     = z(A) - z(B)
βV    = ((LAA - LBA) + (LAB - LBB)) / 2
βP    = ((LAA - LAB) + (LBA - LBB)) / 2
γ     = (LAA - LBA) - (LAB - LBB)
M     = z(可见字) - z(先验字)       仅定义于冲突组
```

`behavior/transcriptions.parquet` 保存逐样本结果，`contrasts.parquet` 保存组对比，`groups.json` 保存机制组顺序，`exclusions.json` 记录排除原因。多 token 候选仍有自由解码结果，当前未实现序列 logprob 对比。

## 3　实验 1 · 逐层定位

对每个合格样本比较无 hook 和只记录 hook 的 logits。通过真实 final norm 和 unembedding 读取每层 residual 的 pre/post 分数。attention 和 MLP 子层记录输出范数。末层两个候选的读出必须复现模型 logits。冲突样本在正 margin 后首次出现连续 `probe.flip_layers` 个负值时记录翻转起点，层号从 0 开始。随后仍可能恢复。

视觉区域做均值池化，独立逻辑回归探测相对身份 A/B。discovery 拟合，selection 选择正则化逆强度 C，heldout 评估。用平衡类别权重并打乱训练标签作对照。跨族 A/B 只是候选对内部标签，不同模板对 A/B 的定义不同，准确率不能直接当作通用汉字识别率。仅在发现集按相邻层 βV、βP 的绝对变化之和选择细查位置。首层使用相对于零的变化。

输出包括 `layer_scores.parquet`、`layer_contrasts.parquet`、`flips.parquet`、`probe_scores.csv`、`layer_curves.png` 和 `candidate_layers.json`。

## 4　实验 2 · 双向激活替换

以原始 recipient 重放每次干预。Δ 等于干预后的 L 减去原始 L。对齐效应在 donor 指向 A 时乘 +1，指向 B 时乘 −1。保留原始方向、变化前后两候选 logits 和冲突 ΔM。同 V 且一致 donor 救援冲突 recipient 时，只有 donor 与 recipient 的 L 差绝对值超过或等于 `min_recovery_gap` 才报告归一化恢复率。反向交换测量诱发效应。

| factor | donor 改变 | 保持固定 |
|---|---|---|
| visual | 目标字形 | 图像上下文、解码前缀 |
| prior | 上下文与前缀 | 目标字形 |
| image | 图像上下文 | 目标字形、解码前缀 |
| prefix | 解码前缀 | 完整图像 |

后两项构造混合输入，可能偏离自然分布。替换位置包括编码器末端、投影器目标格、全部 decoder 层的 post、attention 和 MLP，以及实验 1 候选层的 pre。对照包含同输入、等数量远端视觉 token、候选层的 head 0 及同层其他随机头。远端位置按距离选择，没有再匹配注意力质量。按 discovery 和 selection 的 visual/prior 两因素注意力效应选层，各 split 和因素分别取方向对齐均值的绝对值后再平均。

输出包括 `patch_effects.parquet`、`heatmap.png`、`statistics.json` 和 `candidates.json`。

## 5　实验 3 · 注意力头与 Value

1. 候选层逐头记录目标 query 在全 key 上的 argmax 命中、目标区域质量、视觉总质量、占比、是否冲突及整句正确标记。查看正确转录时筛选 `correct` 列。
2. 在输出投影前替换单头。按 discovery 上的平均有符号对齐效应分别排序。对每个 k，在 selection 上求前 k 个单头均值之和除以 √k，取分数最高者。负效应单独保留。即使全为零也可能有排名，排名本身不提供显著性证据。
3. 冻结头集合，报告 Jaccard、Spearman、排序稳定性和保持每层数量的随机交集。heldout 上作成组 patch、置零和同层随机对照。均匀随机组允许与候选相交。少量贪心 rollout 仅在生成 token 前缀完全匹配时干预目标一步，`fired` 标记实际触发。正常句在原定换位起点测零消融，tokenizer 合并可能导致该步未触发。
4. 对选取的视觉头，仅给投影前的 head 输出加上 `Σ A_recipient[j] × (V_donor[j] − V_recipient[j])`，j 属于目标证据 token。保持本层 Q、K 和权重不变，检查重放权重逐元素相等。下游层正常重算。当前实现聚焦传输，未单独替换 Q/K 路由。

输出包括 `head_alignment.parquet`、`head_scores.parquet`、`head_sets.json`、`head_maps.png`、`statistics.json`、`ablation_results.parquet`、`value_patch_results.parquet` 和 `rollouts.parquet`。

## 6　实验 4 · 节点中介与单边干预

每个因素从已冻结集合按排名每层取一个 sender，最多 `path_pairs` 条，receiver 为同层 MLP。每条路径测双向、自我和同层随机 sender，固定同一 receiver。

| 运行 | 操作 |
|---|---|
| L0 | 原始 recipient |
| Ls | 仅从 donor 替换 sender，记录受影响的 MLP 输出 |
| Lr | 重新运行原始 recipient，仅替换为上一步 MLP 输出 |
| Ls_clamp | 替换 sender，同时将 MLP 输出固定为基线 |

节点中介 `ME = Lr − L0`，阻断 `BE = Ls − Ls_clamp`，总效应 `TE = Ls − L0`。非线性模型中三者无须相等或相加。

单边干预仅将选中 head 经输出投影后的差值注入 MLP 的归一化前输入，保持 residual 旁路为基线。将重算的 MLP 输出独立插回原始运行，记录 `edge_effect`。BF16 舍入可使直接投影差值与先替换 head 再投影的结果略有不同。留出集联合验证包含联合替换、clamp、逐条移除边、剩余效应及随机对照。若某因素仅选出一个头，联合实验退化为单头检验。未覆盖跨层 Q/K/V、跨因素联合交互和任意拓扑的搜索。

输出包括 `path_effects.parquet`、`joint.parquet`、`circuit_nodes.json`、`circuit_edges.json`、`circuit.svg` 和 `heldout_validation.json`。图中虚线仅代表已干预的候选关系。留出集按一致性和证据强度分层。

## 7　统计、恢复与审计

- 先在模板族内聚合，再等权计算均值、95% percentile bootstrap 区间和双侧符号翻转 p 值。对同张统计表中的有效 p 值执行 Benjamini–Hochberg 校正。仅有一个族时区间与 p 值留空。小样本中分位数区间可能很窄，不能据此宣称可泛化的机制。
- 每个阶段有独立目录。运行清单保存实际配置、数据哈希、代码提交、权重版本、运行环境、失败记录、耗时及峰值显存。已成功的阶段重复执行会跳过。失败阶段重试使用原命令。行为基线按图保存整图及裁剪解码，重试时重算 logits 与统计。实验 2、实验 3 单头扫描和实验 4 按完整 quartet 原子保存检查点，包括必要的随机数状态。检查点复用要求源码、配置、权重版本和数据哈希一致，机制实验另校验选组清单。其他部分按阶段重算。
- 变更模型、模板、参数、代码或字体时使用新的 `output_root` 末级目录名，避免意外沿用已经完成的阶段。同一目录一次只运行一个进程。全量模式仍为单进程，尚未做多卡分片与合并。

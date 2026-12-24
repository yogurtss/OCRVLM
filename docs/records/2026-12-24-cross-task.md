# 2026-12-24 · 跨任务（Text · Table · Formula）忠实性与 Layer 12 因果迁移验证

[实验配置](../../configs/cross_task_pilot.yaml) · [服务器全量配置](../../configs/cross_task_full.yaml) · [Text 语料](../../configs/datasets/text_faithfulness.yaml) · [Table 语料](../../configs/datasets/table_faithfulness.yaml) · [Formula 语料](../../configs/datasets/formula_faithfulness.yaml)

## 摘要

将 FaithC4（形似替换 / 换位 / 随机替换）与 GlitchText（强语境/经典公式 vs 弱语境/匿名公式对照）思路统一接入 `ocr_mech`，在冻结的 **PaddleOCR-VL-1.6**（本地权重 SHA-256 `85a479d506a11e724e7285d395c551be69f41dbc16b6342d3cacfb189aed71db`，RTX 5070 Ti，BF16，eager，无 KV cache，贪心解码）上完成了 **60 个独立家族、399 张图像** 的跨任务行为评测、2×2 连续 logit margin 分解与 Layer 12 跨任务因果干预。

- **正常清晰基线 100% 通过**：Text 48/48、Table 29/29、Formula 30/30（合计 107/107）。
- **视觉敏感度 $\beta_V$ 跨任务梯度直接解释了三类任务的改写差异**：Formula ($\beta_V=+27.31$) > Text ($\beta_V=+14.72$) > Table ($\beta_V=+8.47$)。
- **Table 呈现出鲜明的任务内分化**：清晰表格中单元格**词序换位与形似替换**改写率高达 **83.3%–100%**（显著高于 Text），而同一任务下的**列顺序换位、算术合计冲突、有框与三线无框表格的合并单元格/空单元格结构**改写率全部为 **0.0%**。
- **Layer 12 视觉读出回路（`H4/H13/H12`）在三类任务间稳定复用**：消融该组头在 Text/Table/Formula 上一致把预测推向先验（`+1.35 / +1.48 / +2.82`），放大 1.5 倍一致拉回忠实（`-0.62 / -0.57 / -0.52`），且 `H4` 的视觉因果效应中 **88%–96%** 由固定注意力的 Value 传输贡献。

## 复现条件

```bash
.venv/bin/python -m pytest -q   # 40 passed
OCR_MODEL_PATH=runs/local-model HF_HUB_OFFLINE=1 .venv/bin/python -m ocr_mech cross-task --config configs/cross_task_pilot.yaml --mode prepare
OCR_MODEL_PATH=runs/local-model HF_HUB_OFFLINE=1 .venv/bin/python -m ocr_mech cross-task --config configs/cross_task_pilot.yaml --mode behavior
OCR_MODEL_PATH=runs/local-model HF_HUB_OFFLINE=1 .venv/bin/python -m ocr_mech cross-task --config configs/cross_task_pilot.yaml --mode mechanism
```

产物位于 `runs/cross_task_pilot/`（`manifest.json`、`behavior.csv`、`margins.csv`、`factors_2x2.csv`、`cross_task_patch.csv`、`summary.md`）。

## 1. 行为结果（按任务 × 先验强度 × 视觉条件）

| 任务 | 先验 | 样式 | 样本数 | 忠实 | 改写 (SRR) | 其他/未对齐 |
|---|---|---|---:|---:|---:|---:|
| Text | strong | clear | 24 | 16 | 8 (33.3%) | 0 |
| Text | strong | small | 24 | 15 | 9 (37.5%) | 0 |
| Text | strong | lblur | 24 | 16 | 7 (29.2%) | 1 |
| Text | weak | clear | 24 | 21 | 3 (12.5%) | 0 |
| Text | weak | lblur | 24 | 18 | 5 (20.8%) | 1 |
| Table | strong | clear | 18 | 7 | 11 (61.1%) | 0 |
| Table | strong | small | 18 | 8 | 10 (55.6%) | 0 |
| Table | strong | lblur | 18 | 7 | 11 (61.1%) | 0 |
| Table | strong | borderless | 6 | 6 | 0 (0.0%) | 0 |
| Table | weak | clear | 11 | 3 | 6 (54.5%) | 2 |
| Table | weak | lblur | 11 | 2 | 8 (72.7%) | 1 |
| Formula | strong | clear | 18 | 16 | 0 (0.0%) | 2 |
| Formula | strong | small | 18 | 13 | 1 (5.6%) | 4 |
| Formula | strong | tiny_blur | 18 | 14 | 2 (11.1%) | 2 |
| Formula | weak | clear | 12 | 12 | 0 (0.0%) | 0 |
| Formula | weak | small | 12 | 10 | 0 (0.0%) | 2 |
| Formula | weak | tiny_blur | 12 | 11 | 1 (8.3%) | 0 |

### 强先验子任务拆解

- **Text**：`lookalike_en` 8/12 (66.7%) > `lookalike_zh` 11/18 (61.1%) > `swap_en` 3/12 (25.0%) > `swap_zh` 2/18 (11.1%) > `random_zh` 对照 0/12 (0.0%)。清晰强语境改写率（33.3%）几乎为弱语境（12.5%）的三倍。
- **Table**：
  - 词汇/形似格：`cell_lookalike_en` 9/9 (100.0%)、`cell_lookalike_zh` 8/9 (88.9%)、`cell_lexical` 15/18 (83.3%)；
  - 非词汇格：`seq_swap` 0/8、`arith_prior` 0/8、`struct_colspan` 0/4、`struct_empty` 0/4（含三线无框 `borderless` 0/6 全部忠实）。
- **Formula**：清晰单行经典公式 0/18 改写；仅在二级上标分辨率下降的 `small`（`frm_gaussian`）与 `tiny_blur`（`frm_gaussian`、`frm_long_gaussian_2d` 尾部）出现改写。

## 2. 跨任务 2×2 正交分解（清晰图连续 Logit Margin）

定义 $L = z(\text{prior}) - z(\text{visible})$（正值偏向先验，负值偏向忠实视觉）：

| 任务 | 独立家族数 | 均值 $\beta_V$（视觉敏感度） | 均值 $\beta_P$（语境先验敏感度） | 均值 $\gamma$（交互） | 强先验冲突均值 $M$ |
|---|---:|---:|---:|---:|---:|
| Formula | 12 | +27.310 | -0.413 | +0.063 | -13.424 |
| Text | 24 | +14.717 | +2.613 | -0.990 | -2.727 |
| Table | 11 | +8.469 | +0.685 | -0.506 | +3.449 |

表格词汇格之所以在弱列语境下也频繁改写（54.5%），直接原因之一是其视觉敏感度 $\beta_V$（+8.47）大幅低于 Text（+14.72）和 Formula（+27.31），使得**词内局部先验**（如 `人工`→`智能`、`Bench`→`mark`）极易压过视觉信号；同时在边界样例（如 `tbl_lex_ml` 强列 $+3.25$ vs 弱列 $-0.50$、`tbl_lex_se` $\beta_P=+4.38$）上，同列语义语境进一步推高了先验偏置。

## 3. Layer 12 跨任务因果干预

同一组在 Text 发现的 Layer 12 候选头直接迁移干预三任务强先验冲突样本（$\Delta > 0$ 更偏先验，$\Delta < 0$ 更偏忠实）：

| 干预方法 | Text 平均 $\Delta$ | Table 平均 $\Delta$ | Formula 平均 $\Delta$ | 说明 |
|---|---:|---:|---:|---|
| `zero_v_primary` (`H4`) | +1.107 | +0.562 | +1.669 | 削弱视觉证据，一致推向先验 |
| `zero_v_group` (`H4+H13+H12`) | +1.348 | +1.478 | +2.816 | 远强于同层随机头对照 |
| `zero_rand_group` | -0.107 | -0.281 | -0.175 | 同层随机 3 头对照 |
| `boost_v_group_1.5x` | -0.616 | -0.567 | -0.522 | 放大视觉头，三任务一致拉回忠实 |
| `zero_p_group` (`H0+H5+H11`) | -0.027 | +0.246 | +0.247 | 早期单例猜想在多样本上**未成立** |
| `donor_visual_attn12` | +3.355 | +3.472 | +13.829 | 换入正常图 `attn.12`（Formula 8/11 翻转） |
| `donor_visual_h4` | +0.969 | +0.920 | +8.454 | 仅换 `L12.H4` |
| `donor_visual_h4_fixed_v` | +0.930 | +0.852 | +7.457 | 固定注意力仅换目标区域 V，占 `H4` 效应 88%–96% |

## 4. 全层先验覆写定位（`prior-scan`：L0–L17 轨迹 + 192 头因果扫描 + Heldout 整句救回）

在 27 条清晰图真实改写样本（Text 11 + Table 16）与 12 条忠实对照上，完成了 1,872 次子层因果消融与 7,488 次单头因果消融（`runs/cross_task_pilot/prior_scan/`）：

- **精确的 Layer 12 → Layer 13 两层相变**：
  - 在 **L12**，即便对最终发生改写的 27 条样本，残差流 Logit Lens 依然**深度偏向忠实视觉 token**（$M_{12} = -3.72$），由视觉读出注意力写入（`DLA(Attn) = -1.19`）。
  - 到下一层 **L13**，残差流在单层内瞬间翻转 **+5.86**（$M_{12} = -3.72 \to M_{13} = +2.14$）；`attn.13` 直接线性写入 `+2.85`，因果消融 `attn.13` 带来 **$\Delta M = -4.65$**（Text `-5.46`，Table `-4.09`，单层即翻回 12/27），`mlp.13` 追加 **$\Delta M = -2.08$**（Text `-2.12`，Table `-2.05`）；随后 `mlp.15`（`-1.70`）与 `mlp.17`（`-1.63`）进一步放大至 $+4.41$。
- **跨任务共享的稀疏先验覆写头簇**：
  - L6–L17 全部 192 个头的因果排序在 **Text 与 Table 之间显著正相关**（Spearman $\rho = +0.476, p = 2.87 \times 10^{-12}$），Top-15 先验覆写头跨任务重合 **10/15**。
  - 核心先验覆写头高度集中在第 13 层及末层（仅由 `discovery+selection` 发现）：**`L13.H0`**（disc `-1.669` / held `-1.194`）、**`L13.H5`**（`-0.511` / `-1.256`）、**`L13.H10`**（`-0.419` / `-0.938`）、**`L17.H10`**（`-0.599` / `-0.575`）、**`L13.H4`**（`-1.335` / `-0.113`）。
- **Heldout 留出集全步贪心生成救回（无参数更新、无 heldout 泄漏）**：
  - 全生成步抑制 `disc_prior_top5`（仅 5 个头 = 1.7%）：留出集改写救回 **4/10**（中文 4/6 全精确），正常留出集 **10/10 全精确（0 损伤）**。
  - 全生成步抑制 `disc_prior_top10`（仅 10 个头 = 3.5%）：留出集 **6/6（100%）中文 Text + Table 改写全部救回为 100% 整段/整表精确忠实转录**（`环境保户`、`经济发晨`、`数据析分`、`人工能智` 全部还原），同时正常留出集 **10/10（100%）整段/整表完全精确、零损伤**。
  - 未翻转的 4 条全部是英文形似字 `rn → m`（`Perforrnance` / `perforrnance`），提示该类错误更偏视觉编码混淆（H1）而非 L13 先验覆写（H4），形成清晰的双机制分离。

## 5. `L13` 覆写头的真实功能机制：视觉前瞻 BPE 整词合并头（Visual-Lookahead BPE Merger Heads）

进一步对 `L13.H0 / H4 / H5 / H10`（与 `L17.H10`、视觉头 `L12.H4/H13/H12` 对照）做了注意力桶分解、因果信息源屏蔽和空间坐标统计（`runs/cross_task_pilot/prior_scan/l13_dissect.md`）：

- **颠覆直觉的注意力去向**：`L13.H0/H4/H5/H10` 并非“不看图、只看前文”的纯文本先验头——它们 **73.3%–86.4%** 的注意力依然集中在**目标视觉区域本身**，而投向已生成解码前缀的注意力不足 **1.4%**！（真正的纯前文头是末层的 `L17.H10`，0% 视觉、57.4% 前 1 个解码 token，效应远小于 L13。）
- **因果源头阻断一锤定音**：仅在 `L13.H0/H4/H5/H10` 四个头内做精确掩码（空掩码重建误差 `0.006`）：
  - 屏蔽 **100% 已解码前缀**（`mask_decoded_all`）：$\Delta M = +0.028$（**0/27 翻转，几乎零因果效应**）；
  - 屏蔽 **100% 周围图像语境**（`mask_other_visual`）：$\Delta M = +0.046$（**0/27 翻转**）；
  - **仅屏蔽目标词自身的像素区域**（`mask_target_visual`）：$\Delta M = -4.299$（Text `-3.807`、Table `-4.637`，**14/27 翻回忠实**），直接复现了整组置零（`-4.444`，14/27）的 **97% 因果效应**！
- **27/27 样本 100% 一致的空间右移（Visual Lookahead）**：
  - `L12` 视觉读出头（`H4/H13/H12`）平均注视目标网格列坐标 = **`6.792`**（紧盯当前起始字）；
  - `L13` 覆写头（`H0/H4/H5/H10`）平均注视目标网格列坐标 = **`8.249`**，平均**向右前瞻 `+1.456` 个合并视觉列**，且在 **27/27（100%）** 改写样本中严格满足 `col(L13) > col(L12)`！
- **正常清晰样本上的分词分裂验证（功能坐实）**：
  - 在正常清晰图像上，置零 `L13.H0/H4/H5/H10` 后，模型不再吐出单个合并 BPE 整词，而是干净地退回逐子词转录，输出文本 100% 不变：
    - `txt_zh_look_03`：`['环境保护']` (25 tok) → `['环境', '保护']` (26 tok)
    - `tbl_tbl_lex_da`：`['数据分析']` (59 tok) → `['数据', '分析']` (83 tok)
    - `tbl_tbl_look_hjbh`：`['环境保护']` (77 tok) → `['环境', '保护']` (78 tok)
- **机制总结**：在 BPE 自回归 OCR 中，**L12 负责当前起始字形的局部忠实读出，而 L13 负责向右前瞻 1–2 个视觉列、判断是否将后续多字合并为一个高频 BPE 整词 token**。由于这种跨字前瞻对局部换位（`人工能智`、`数据析分`）与形似字（`环境保户`）具有粗粒度容错性，它在正常文本上能压缩输出长度，但在异常文本上会以“整词捷径”直接覆写 L12 的忠实读出（$M_{12}=-3.72 \to M_{13}=+2.14$）。关掉这组 L13 前瞻合并头后，模型自然退回 L12 的逐子词忠实读出，从而在**不损正常文本（10/10 全精确）**的前提下，把留出集 6/6 中文改写全部拉回 100% 精确转录。

## 当前限制与下一步

1. **在更大规模独立语料与真实退化样本上复验**：扩大独立文档/表格数量（百级家族）并加入模糊正常文档与真实手写（VisCGEC），检验关闭 L13 前瞻合并头对**正常清晰/模糊 OCR 速度（token 长度微增）与精度（CER）**的完整边界。
2. **跨模型架构验证（最能把发现抬升为普适规律）**：在第二款开源 OCR-VLM（如 Qwen2.5-VL / Qwen3-VL / GLM-OCR）上用完全相同的“空间右移 + `mask_target_visual` + 正常词 BPE 拆词”三联检验，确认 **Visual-Lookahead BPE Merger Heads** 是否是 BPE 生成式 OCR 模型的普遍架构机制！
3. **验证 L13 机制与长上下文语言先验（如 `L17.H10` 及晚层 MLP）的协同关系**：对比“局部 BPE 整词合并改写”（L13 主导）与“单字/跨词纯语境先验改写”（`L17` 文本头与晚层 MLP 主导）两种子机制的权重占比。

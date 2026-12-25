# 2026-12-24 · 跨任务（Text · Table · Formula）忠实性与 Layer 12 因果迁移验证

[实验配置](../../configs/cross_task_pilot.yaml) · [服务器全量配置](../../configs/cross_task_full.yaml) · [Text 语料](../../configs/datasets/text_faithfulness.yaml) · [Table 语料](../../configs/datasets/table_faithfulness.yaml) · [Formula 语料](../../configs/datasets/formula_faithfulness.yaml)

[四模型对照](2026-12-24-cross-architecture.md) · [计分口径与结果复核](2026-12-24-review.md) · [结构研究方案](../TABLE_STRUCTURE_RESEARCH.md)

## 摘要

将 FaithC4（形似替换 / 换位 / 随机替换）与 GlitchText（强语境/经典公式 vs 弱语境/匿名公式对照）思路统一接入 `ocr_mech`，在冻结的 **PaddleOCR-VL-1.6**（本地权重 SHA-256 `85a479d506a11e724e7285d395c551be69f41dbc16b6342d3cacfb189aed71db`，RTX 5070 Ti，BF16，eager，无 KV cache，贪心解码）上完成了 **60 个家族、399 张图像** 的跨任务行为评测、2×2 连续 logit margin 分解与 Layer 12 跨任务因果干预。

- **正常清晰图目标检查 100% 通过**：Text 48/48、Table 29/29、Formula 30/30（目标合计 107/107，全输出完全正确 100/107）。
- **视觉敏感度 $\beta_V$ 的跨任务均值排序**：Formula ($\beta_V=+27.31$) > Text ($\beta_V=+14.72$) > Table ($\beta_V=+8.47$)。
- **Table 呈现出鲜明的任务内分化**：清晰表格中单元格**词序换位与形似替换**改写率高达 **83.3%–100%**，而同一任务下的**列顺序换位、算术合计冲突、有框与三线无框表格的合并单元格/空单元格结构**改写率全部为 **0.0%**。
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

## 2. 跨任务 2×2 配对比较（清晰图连续 Logit Margin）

定义 $L = z(\text{prior}) - z(\text{visible})$（正值偏向先验，负值偏向忠实视觉）：

| 任务 | 独立家族数 | 均值 $\beta_V$（视觉敏感度） | 均值 $\beta_P$（语境先验敏感度） | 均值 $\gamma$（交互） | 强先验冲突均值 $M$ |
|---|---:|---:|---:|---:|---:|
| Formula | 12 | +27.310 | -0.413 | +0.063 | -13.424 |
| Text | 24 | +14.717 | +2.613 | -0.990 | -2.727 |
| Table | 11 | +8.469 | +0.685 | -0.506 | +3.449 |

表格弱语境改写率为 6/11。样本 `tbl_lex_ml` 的强弱语境 margin 分别为 +3.25 和 −0.50，`tbl_lex_se` 的语境敏感度为 +4.38。不同语境也改变了画布宽度、文字位置或前缀，需固定这些因素后再判断语义的独立贡献。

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

清晰自由生成有 28 张改写图。其中 27 张在首个分歧位置的最终 margin 为正（Text 11、Table 16）。子层消融使用这 27 张与 25 张忠实对照，共 1,872 次。单头消融使用 27 张与 12 张忠实对照，共 7,488 次。产物在 `runs/cross_task_pilot/prior_scan/`。

- **L12 到 L13 的平均偏好变化**。27 张中 26 张向常见候选移动，13 张发生负到正的翻转。
  - 在 **L12**，即便对最终发生改写的 27 条样本，残差流 Logit Lens 的均值偏向图中候选（$M_{12} = -3.72$），由视觉读出注意力写入（`DLA(Attn) = -1.19`）。
  - 到下一层 **L13**，平均分数差增加 **+5.86**（$M_{12} = -3.72 \to M_{13} = +2.14$）；`attn.13` 直接线性写入 `+2.85`，因果消融 `attn.13` 带来 **$\Delta M = -4.65$**（Text `-5.46`，Table `-4.09`，单层即翻回 12/27），`mlp.13` 追加 **$\Delta M = -2.08$**（Text `-2.12`，Table `-2.05`）；随后 `mlp.15`（`-1.70`）与 `mlp.17`（`-1.63`）进一步放大至 $+4.41$。
- **跨任务共享的稀疏先验覆写头簇**：
  - L6–L17 全部 192 个头的因果排序在 **Text 与 Table 之间显著正相关**（Spearman $\rho = +0.476, p = 2.87 \times 10^{-12}$），Top-15 先验覆写头跨任务重合 **10/15**。
  - 核心先验覆写头高度集中在第 13 层及末层（仅由 `discovery+selection` 发现）：**`L13.H0`**（disc `-1.669` / held `-1.194`）、**`L13.H5`**（`-0.511` / `-1.256`）、**`L13.H10`**（`-0.419` / `-0.938`）、**`L17.H10`**（`-0.599` / `-0.575`）、**`L13.H4`**（`-1.335` / `-0.113`）。
- **Heldout 留出集全步贪心生成救回（冻结权重，按开发样本选头）**：
  - 全生成步抑制 `disc_prior_top5`（仅 5 个头 = 1.7%）：留出集改写救回 **4/10**（中文 4/6 全精确），正常留出集 **10/10 全精确（0 损伤）**。
  - 全生成步抑制 `disc_prior_top10`（仅 10 个头 = 3.5%）：留出集 **6/6（100%）中文 Text + Table 改写全部救回为 100% 整段/整表精确忠实转录**（`环境保户`、`经济发晨`、`数据析分`、`人工能智` 全部还原），同时正常留出集 **10/10（100%）整段/整表完全精确、零损伤**。
  - 未翻转的 4 条全部是英文形似字 `rn → m`（`Perforrnance` / `perforrnance`），提示该类错误更偏视觉编码混淆（H1）而非 L13 先验覆写（H4），还需独立的编码器干预检验。

## 5. `L13` 候选头与视觉前瞻假设

进一步对 `L13.H0 / H4 / H5 / H10`（与 `L17.H10`、视觉头 `L12.H4/H13/H12` 对照）做了注意力桶分解、因果信息源屏蔽和空间坐标统计（`runs/cross_task_pilot/prior_scan/l13_dissect.md`）：

- **注意力分布**：`L13.H0/H4/H5/H10` 并非“不看图、只看前文”的纯文本先验头——它们 **73.3%–86.4%** 的注意力依然集中在**目标视觉区域本身**，而投向已生成解码前缀的注意力不足 **1.4%**！（真正的纯前文头是末层的 `L17.H10`，0% 视觉、57.4% 前 1 个解码 token，效应远小于 L13。）
- **信息源屏蔽**：仅在 `L13.H0/H4/H5/H10` 四个头内做精确掩码（空掩码重建误差 `0.006`）：
  - 屏蔽 **100% 已解码前缀**（`mask_decoded_all`）：$\Delta M = +0.028$（**0/27 翻转，几乎零因果效应**）；
  - 屏蔽 **100% 周围图像语境**（`mask_other_visual`）：$\Delta M = +0.046$（**0/27 翻转**）；
  - **仅屏蔽目标词自身的像素区域**（`mask_target_visual`）：$\Delta M = -4.299$（Text `-3.807`、Table `-4.637`，**14/27 翻回忠实**），直接复现了整组置零（`-4.444`，14/27）的 **97% 因果效应**！
- **27/27 样本 100% 一致的空间右移（Visual Lookahead）**：
  - `L12` 视觉读出头（`H4/H13/H12`）平均注视目标网格列坐标 = **`6.792`**（紧盯当前起始字）；
  - `L13` 覆写头（`H0/H4/H5/H10`）平均注视目标网格列坐标 = **`8.249`**，平均**向右前瞻 `+1.456` 个合并视觉列**，且在 **27/27（100%）** 改写样本中严格满足 `col(L13) > col(L12)`！
- **正常清晰图的拆词案例**：
  - 在正常清晰图像上，置零 `L13.H0/H4/H5/H10` 后，模型不再吐出单个合并 BPE 整词，而是干净地退回逐子词转录，以下三例的输出文本不变：
    - `txt_zh_look_03`：`['环境保护']` (25 tok) → `['环境', '保护']` (26 tok)
    - `tbl_tbl_lex_da`：`['数据分析']` (59 tok) → `['数据', '分析']` (83 tok)
    - `tbl_tbl_look_hjbh`：`['环境保护']` (77 tok) → `['环境', '保护']` (78 tok)
- **待验证解释**。L13 可能借助更靠右的视觉信息预测常见词块。上述拆词例子涉及 L13 四头，第 4 节整句救回 6/10 使用跨层 Top-10。不能把整组干预的结果归因于其中四个头。

## 后续工作

[四模型对照](2026-12-24-cross-architecture.md)与[模糊、手写评测](2026-12-24-mitigation.md)已完成初步复测。下一步需控制词频、分词长度和几何布局，区分 L13 局部视觉区域与末层前缀信息的作用。现有扫描跳过合并与空单元格，结构机制见[后续实验设计](../TABLE_STRUCTURE_RESEARCH.md)。

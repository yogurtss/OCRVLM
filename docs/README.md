# OCR 研究文档

[**三款 OCR 的机制与改进**](records/2026-12-28-progress.md) · [两份 mini 的逐项分数](records/2026-12-28-mini.md) · [前期基线](records/2026-12-27-miniset.md) · [多抄了谁的字，又把谁的字改了](records/2026-12-27-evidence.md) · [三模型实验复核](EVIDENCE_RUNS.md) · [相关工作与反例](records/2026-12-27-positioning.md)

[dev 分支方法清单、数据迁移与多卡批量测试](DEV_MATRIX.md) · [YAML 配置、抽样与实验追溯](EXPERIMENT_TRACKING.md)

[项目首页与安装](../README.md) · [**BVCE-C3E 贝叶斯因果后果验证**](records/2026-12-26-bvce-c3e-unified.md) · [DS-DCD+ 双通道去偏](records/2026-12-25-ds-dcd-unified.md) · [对比解码消融与算法改进](records/2026-12-25-hncd-v2-ablation.md) · [结果复核](records/2026-12-24-review.md) · [表格结构研究方案](TABLE_STRUCTURE_RESEARCH.md)

[原文保真机制、算法与真实结果](records/2026-12-26-frozen-ocr.md) · [**NeurIPS 2026 与 ICLR 2027 调研、避坑与双候选重渲染评估**](NEURIPS26_ICLR27_DIRECTIONS.md) · [ICLR 2027 OCR 论文与评审](ICLR27_OCR_METHOD_REVIEW.md) · [本地与服务器复现协议](FROZEN_OCR_PROTOCOL.md)

## 从哪里开始

| 想了解的问题 | 推荐阅读 |
|---|---|
| 从图上的“构买”到一次可靠的改字，证据是什么？ | [手写原文保真研究](records/2026-12-26-frozen-ocr.md)从邻字干预、反例和自动候选走到按可见前缀比较的 `cover_lines`，并复核旧路线和三任务实际收益。[固定协议](FROZEN_OCR_PROTOCOL.md)提供本地小集、缓存、消融和服务器命令。 |
| 对比解码与自蒸馏如何缓解先验改写？ | [2026-12-25 HNCD 与 HNSD](records/2026-12-25-hncd.md) 介绍一维水平邻域对比解码（单次 ViT 编码）与 KL 自蒸馏目标，给出三款模型在 375 块历史混合评测集上的评测及表格 TEDS/TEDS-S 结果。 |
| 词长惩罚、垂直滤波与 BPE 子词约束对比如何？ | [2026-12-25 对比解码基线消融与算法改进](records/2026-12-25-hncd-v2-ablation.md) 修复解码循环等价性与历史数据集划分，报告开发集 9 组对照（同输入双分支、词长惩罚、二维高斯、一维垂直滤波、BPE 子词长度/空格/单步前瞻约束与 Top-$K$ 截断）。 |
| 模拟审稿指出了哪些风险？ | [HNCD 与 HNSD 模拟评审](records/2026-12-25-hncd-review.md) 与 [2026-12-24 结果复核](records/2026-12-24-review.md) 独立核查统计分母、单步概率翻转上界、训练变量控制及表格跨列案例。 |
| ICLR 2027 相关工作如何影响方案？ | [OCR 专题](ICLR27_OCR_METHOD_REVIEW.md)区分评审讨论、论文正文和投稿摘要，说明应做的强对照和可主张的新发现。[之前的跨领域调研](ICLR27_RESEARCH_REVIEW.md)梳理相邻的对比解码、在线自蒸馏与反事实干预工作。 |
| 表格结构因果实验如何设计？ | [结构反事实与两种干预方法](TABLE_STRUCTURE_RESEARCH.md) 包含研究问题、384 张发现集、因果对照、训练与评估数据分工。 |
| 最初的机制实验计划是什么？ | [2026-12-23 原始研究与实现计划](../OCR_Mechanistic_Interpretability_Codex_Plan_20261223.md) 保留最初的文献调研、假设和工程验收要求。 |

## 实验记录

按问题查阅原始实验。模型编号和日期相同的几份报告可能复用输入图像，样本数不能直接相加。

| 主题 | 记录与用途 |
|---|---|
| 起点、停笔与异常词 | [小集结果](records/2026-12-27-miniset.md) · [真实配准与机制实验](records/2026-12-27-evidence.md) · [命令和模型指纹](EVIDENCE_RUNS.md) · [原有方法对照](records/2026-12-26-dataset-metrics.md) |
| 基线验收 | [Toy 与 Paddle 1.6](records/2026-12-23.md) 分别记录 CPU 流程和真实模型 smoke。 |
| 文字换位 | [印刷体诗句](records/2026-12-24-print.md) · [手写与外部语料](records/2026-12-24.md) · [段落与跨字形重放](records/2026-12-24-documents.md) |
| 跨任务与跨模型 | [四模型总表](records/2026-12-24-cross-architecture.md) · [Paddle 1.6 跨任务](records/2026-12-24-cross-task.md) · [Paddle 1.8](records/2026-12-24-paddle18.md) · [OvisOCR3](records/2026-12-24-ovisocr3.md) · [OXR-1.0](records/2026-12-24-oxr1.md) |
| 早期注意力头干预 | [五种解码方式](records/2026-12-24-mitigation.md) 比较注意力头置零/门控的目标改写率和 CER；[结果复核](records/2026-12-24-review.md) 按整句与整表完全正确重计。 |
| 特征层对比解码与自蒸馏 | [HNCD 与 HNSD 初版](records/2026-12-25-hncd.md) · [模拟评审](records/2026-12-25-hncd-review.md) · [9 组基线消融与 HNCD v2 改进](records/2026-12-25-hncd-v2-ablation.md) · [OACD 正交双轴（OCR + 表格结构联合优化）](records/2026-12-25-oacd-table-structure.md) · [DS-DCD+ 深度分层双通道去偏](records/2026-12-25-ds-dcd-unified.md) · [**BVCE-C3E 贝叶斯视觉证据与因果后果交叉验证**](records/2026-12-26-bvce-c3e-unified.md) |

## 实施与复现

| 任务 | 入口 |
|---|---|
| 运行与复核 | [服务器指南](SERVER_RUNS.md) · [实验协议与统计](EXPERIMENT_PROTOCOL.md) · [模型适配](MODEL_ADAPTER.md) |
| 构造文字案例 | [阅读顺序与错位评分](READING_ORDER.md) · [长段落和手写实验](DOCUMENT_EXPERIMENTS.md) |
| 复核对比解码与自蒸馏 | [开发集消融配置](../configs/hncd_dev_ablation.yaml) · [全量评测配置](../configs/hncd_full.yaml) · [LoRA 自蒸馏配置](../configs/hnsd_train.yaml) |
| 复核跨任务结果 | [试验配置](../configs/cross_task_pilot.yaml) · [复现命令](records/2026-12-24-cross-task.md#复现条件) · [表格样本定义](../configs/datasets/table_faithfulness.yaml) |
| 新增记录 | 复制[实验记录模板](records/TEMPLATE.md) 到 `records/YYYY-MM-DD-主题.md`，在上表补链接。保留原始数据路径，注明哪些结果来自同一批图。 |

仓库保留报告与小型示例。权重、逐次推理文件和缓存位于各自运行环境，复核报告末尾列出本地文件名。

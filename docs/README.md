# OCR 研究文档

[项目首页与安装](../README.md) · [结果复核](records/2026-12-24-review.md) · [表格结构研究方案](TABLE_STRUCTURE_RESEARCH.md)

## 从哪里开始

| 想了解的问题 | 推荐阅读 |
|---|---|
| 免训练与训练如何统一缓解改写？ | [2026-12-25 HNCD 与 HNSD](records/2026-12-25-hncd.md) 提出 1D 水平邻域对比解码（零选头、1× ViT），给出三模型 375 块盲测与表格 TEDS/TEDS-S 结果，以及统一的 KL 自蒸馏训练方案。 |
| 哪些结论已有数据支持？ | [2026-12-24 结果复核](records/2026-12-24-review.md) 汇总四个模型、同一跨列案例、逐层翻转与门控误伤。引用这些结果时以复核中的样本范围和分母为准。 |
| ICLR 2027 的近邻工作如何影响选题？ | [研究趋势、评审讨论与方案修订](ICLR27_RESEARCH_REVIEW.md) 同口径比较两年投稿，复核五种解码的上限，提出同一视觉位置中局部与上下文信息的因果检验。 |
| 下一轮怎么做？ | [结构反事实与两种干预方法](TABLE_STRUCTURE_RESEARCH.md) 包含研究问题、384 张发现集、因果对照、训练与评估数据分工。尚未执行。 |
| 最初为什么做这四个实验？ | [2026-12-23 原始研究与实现计划](../OCR_Mechanistic_Interpretability_Codex_Plan_20261223.md) 保留最初的文献调研、假设和工程验收要求。 |

## 实验记录

按问题查阅原始实验。模型编号和日期相同的几份报告可能复用输入图像，样本数不能直接相加。

| 主题 | 记录与用途 |
|---|---|
| 基线验收 | [Toy 与 Paddle 1.6](records/2026-12-23.md) 分别记录 CPU 流程和真实模型 smoke。 |
| 文字换位 | [印刷体诗句](records/2026-12-24-print.md) · [手写与外部语料](records/2026-12-24.md) · [段落与跨字形重放](records/2026-12-24-documents.md) |
| 跨任务与跨模型 | [四模型总表](records/2026-12-24-cross-architecture.md) · [Paddle 1.6 跨任务](records/2026-12-24-cross-task.md) · [Paddle 1.8](records/2026-12-24-paddle18.md) · [OvisOCR3](records/2026-12-24-ovisocr3.md) · [OXR-1.0](records/2026-12-24-oxr1.md) |
| 干预及副作用 | [五种解码方式](records/2026-12-24-mitigation.md) 比较目标改写率和 CER。[结果复核](records/2026-12-24-review.md) 另按整句与整表完全正确计分。 |
| HNCD / HNSD | [1D 水平邻域对比解码与自蒸馏](records/2026-12-25-hncd.md) 三模型盲测锁盒（含表格 TEDS / TEDS-S）与服务器 YAML 全量运行配置。 |

## 实施与复现

| 任务 | 入口 |
|---|---|
| 运行与复核 | [服务器指南](SERVER_RUNS.md) · [实验协议与统计](EXPERIMENT_PROTOCOL.md) · [模型适配](MODEL_ADAPTER.md) |
| 构造文字案例 | [阅读顺序与错位评分](READING_ORDER.md) · [长段落和手写实验](DOCUMENT_EXPERIMENTS.md) |
| 复核跨任务结果 | [试验配置](../configs/cross_task_pilot.yaml) · [复现命令](records/2026-12-24-cross-task.md#复现条件) · [表格样本定义](../configs/datasets/table_faithfulness.yaml) |
| 新增记录 | 复制[实验记录模板](records/TEMPLATE.md) 到 `records/YYYY-MM-DD-主题.md`，在上表补链接。保留原始数据路径，注明哪些结果来自同一批图。 |

仓库保留报告与小型示例。权重、逐次推理文件和缓存位于各自运行环境，复核报告末尾列出本地文件名。

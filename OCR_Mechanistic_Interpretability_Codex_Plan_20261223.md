# Seeing versus Knowing：生成式 OCR 的视觉证据与内部先验冲突机制

**Research & implementation plan | 2026-12-23 | v1.0**

> 本文保留首版研究计划与验收标准。当前运行方式见[项目首页](README.md)，已有结果与下一轮方案见[文档索引](docs/README.md)。

面向 Codex / Work 的独立项目执行说明。建议工程路径：WSL `~/projects/ocr-mechanistic`；默认模型 PaddleOCR-VL-1.6；支持通过 YAML 更换 OCR 模型。当前文件是研究与工程规格，不是已经实现或完成 GPU 实验的代码。初期只要求真实模型的小规模端到端调通；大规模实验由用户在服务器运行。不要为了获得预期结论而选择性报告结果。

## 0. 任务范围与原则

用户观察：将文字的真实排列打乱，人和生成式 OCR 有时仍会自动读成正常语序。例如图片中明确写着“我们一起去公园步散”，OCR 却输出“我们一起去公园散步”。对忠实转录而言，后者是错误，即使语言更自然。

**核心问题：当视觉证据与语言/结构/知识先验冲突时，模型在什么计算阶段、通过什么因果通路偏向了先验？**

- 第一阶段只做机制研究，不训练 OCR 模型、不设计 GRPO、不追求 SOTA。可训练独立轻量 probe，但不更新目标模型权重。
- 先研究文本 OCR，后续用同一干预框架迁移到表格、公式；不要为每个任务堆一套独立算法。
- 不预设一定存在“先验头”、一定发生于 FFN、或一定是视觉信息被覆盖。定位、相关性、因果性、通路级解释必须分开。
- 小规模调通优先：数据生成 → 行为验证 → Experiment 1（逐层 probing）→ Experiment 2（activation patching）→ Experiment 3（功能头）→ Experiment 4（path patching / 因果通路）。Experiment 0 是共同前置步骤，不是额外主实验。
- 默认单模型、单 GPU、FP32 分数计算、BF16 推理、贪心解码。WSL 不具备真实模型运行条件时，先完成 mock/toy 测试，并明确真实模型仍未验收；不能将 mock 成功写成 PaddleOCR-VL 已调通。
- Git：代码、测试、配置、文档和小规模合成示例入库；模型权重、完整数据、激活缓存、服务器日志、密钥不入库。优先私有仓库，除非用户明确指定公开仓库。仓库不存在时由有权限的执行环境创建或由用户提供远程地址；不要擅自写入无关项目。

---

## 1. 文献调研及与本研究的关系

### 1.1 核心阅读清单（按本课题相关性）

| 优先级 | 论文 | 与本课题的关系 | 原文 / 代码 |
|---|---|---|---|
| P0 | From Retrieval to Recognition: How Vision–Language Models Become OCR Specialists (Huangfu et al., 2026) | 全序列 OCR 的证据定位、head 筛选、消融和固定注意力的 Value 干预 | [arXiv](https://arxiv.org/abs/2609.21543) · [OpenReview](https://openreview.net/forum?id=zogux71Kbu) |
| P0 | Do VLMs Read or Rewrite? On Transcription Faithfulness in Vision-Language Models (Lee et al., Findings of EMNLP 2026) | 最直接的自动改写现象及 FFN 表征研究；必须作为主要相关工作和行为基线 | [ACL](https://aclanthology.org/2026.findings-emnlp.1368/) · [arXiv](https://arxiv.org/abs/2607.21617) |
| P0 | Vision-Default, Prior-Override: Causal Mechanisms of Perception-Knowledge Conflict in Vision-Language Models (Lietzow et al., Findings of EMNLP 2026) | 视觉与知识冲突的 head 级因果解释；借鉴双向 patch 和路由/写入功能区分 | [ACL](https://aclanthology.org/2026.findings-emnlp.2034/) · [arXiv](https://arxiv.org/abs/2606.28273) |
| P0 | Dual-Pathway Circuits of Object Hallucination in Vision-Language Models (Liu et al., 2026) | 视觉 grounding 与幻觉通路、条件依赖和冗余分析 | [arXiv](https://arxiv.org/abs/2605.13156) · [代码](https://github.com/jiaxin26/DualPath-VLM) |
| P1 | Visual Merit or Linguistic Crutch? A Close Look at DeepSeek-OCR (Liang et al., 2026) | 语义扰动、视觉压缩与先验依赖的行为证据 | [arXiv](https://arxiv.org/abs/2601.03714) · [代码](https://github.com/dududuck00/DeepSeekOCR) |
| P1 | How Do Large Vision-Language Models See Text in Image? Unveiling the Distinctive Role of OCR Heads (Baek et al., EMNLP 2025) | 从局部文字检索定位 OCR head 的前置工作 | [ACL 论文检索](https://aclanthology.org/search/?q=Unveiling%20the%20Distinctive%20Role%20of%20OCR%20Heads) |
| P1 | Retrieval Head Mechanistically Explains Long-Context Factuality (Wu et al., 2024) | 文本 retrieval/copy head 定位的基础 | [arXiv](https://arxiv.org/abs/2404.15574) |
| P1 | Can Retrieval Heads See Images? Multimodal Retrieval Heads in Long-Context Vision-Language Models (2026) | 检索通路跨模态共享 | [arXiv](https://arxiv.org/abs/2605.27243) |
| P1 | PaddleOCR-VL-1.6 Technical Report (Zhang et al., 2026) | 默认实验模型、区域识别任务和后训练背景 | [报告](https://arxiv.org/abs/2606.03264) · [模型卡](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6) |
| P1 | What do VLMs NOTICE? (Golovanevsky et al., NAACL 2025) | 采用自然的图像反事实而不是噪声作为唯一干预源 | [ACL 论文检索](https://aclanthology.org/search/?q=What%20do%20VLMs%20NOTICE) |

### 1.2 最接近的研究：Do VLMs Read or Rewrite?

FaithC4 使用 1,455 份英文、中文、韩文文档，包含乱序、随机字符替换、形似字符替换，评估 15 个系统。ACL 正式论文报告英文扰动下，通用 VLM 的 WER 最多增加 4.5 个百分点，OCR 专用 VLM 增加 0.2–2.3 个百分点，传统 OCR 低于 0.6 个百分点。Qwen3-VL-4B 最后一层 FFN 的表征相似性与改写相关；短词更容易被改写。

**与我们的区别：** 现象和逐层表征分析并非新贡献。我们要研究视觉字符身份、图像语境和解码前缀各自的因果作用，验证具体组件和组件之间的边，再检验表格、公式是否复用该机制。FaithC4 若已可获取，用作外部行为验证；不依赖其发布才能开始合成实验。

### 1.3 Vision-Default, Prior-Override 与 Dual-Pathway

前者对视觉事实与记忆知识冲突的 VQA 进行残差流、注意力和 MLP 干预。文中报告少量后半网络的 head（2.5%–4.8%）对先验回答有因果作用，并区分影响信息路由与直接写入答案的功能。其干预效果不能直接外推到 OCR。后者研究物体幻觉，显示两类通路的效应可能随条件变化，并采用独立数据验证干预与迁移。

本项目吸收两点：① 同时估计证据路径与先验路径，而非只发现错误头；② 需要检验节点间的因果依赖、条件效应、冗余和跨任务迁移。不得把其 VQA 效果当作本项目已取得的 OCR 结果。

### 1.4 OCR 语言先验的其他行为证据

Visual Merit or Linguistic Crutch? 在特定 DeepSeek-OCR 语义破坏/压缩设置下报告精度约从 90% 降到 20%，并观察视觉 token 越少时先验依赖越强。这不是 PaddleOCR-VL 的通用精度结论，也不能单独证明“先看对再改错”。后续可用其扰动策略以及局部字符清晰度控制做复现。

### 1.5 之前的 ICLR 2027 / OCR 调研索引

下面保留前次调研的拓展阅读，供后续任务参考，不是本阶段训练任务。**论文存在与会议录用是两件事**：本次查到 AgenticDoc 有作者录用声明；From Retrieval to Recognition 的 OpenReview 最终决定页面未能直接核实；其余表项不在本文件中重新宣称正式录用。先前调研中的作者声明、第三方索引、AC 推荐不能代替正式 decision。官方入口：[ICLR 2027 OpenReview](https://openreview.net/group?id=ICLR.cc/2027/Conference)。

| 工作 | 方法与借鉴点 | 入口 |
|---|---|---|
| AgenticDoc / Perceiving Before Cognizing | 图像增强的独立决策 Agent；A2T-OPD；可用于未来视觉证据可访问性干预。报告 Wild-OmniDocBench 13 个 parser 平均 +7.15 | [arXiv](https://arxiv.org/abs/2612.34107) |
| ArmorOCR | 特权变换图像的 on-policy 自蒸馏，再做 GRPO；未来探索感知缺陷修复 | [arXiv](https://arxiv.org/abs/2608.20122) · [GitHub](https://github.com/ant-research/ArmorOCR) · [AdvSpot](https://huggingface.co/datasets/inclusionAI/advspot-public) |
| FineRich | HTML 可控合成、区域级证据、34K 训练数据及 region-to-image OPSD；借鉴源文件可追溯的 bbox / GT | [arXiv](https://arxiv.org/abs/2612.11339) · [GitHub](https://github.com/inclusionAI/FineRich) |
| TeXForm | LaTeX 归一化安全性及视觉等价性审计；扩展公式时应避免将等价渲染当作错误 | [投稿与审稿索引](https://acceptodds.com/papers/iclr2027-32913) |
| ReflowDiff | 跨版式的细粒度文本差异检测；以后研究阅读顺序及视觉证据追踪 | [OpenReview 会议入口](https://openreview.net/group?id=ICLR.cc/2027/Conference) |
| LAYER | OCR-free 信息提取中的隐式版面证据；属于相邻任务，不作初期主实验 | [OpenReview 会议入口](https://openreview.net/group?id=ICLR.cc/2027/Conference) |
| Chronicles-OCR | 古文字、长尾字符及跨字体迁移；后续可扩展视觉先验 | [arXiv](https://arxiv.org/abs/2605.11960) · [代码](https://github.com/VirtualLUOUCAS/Chronicles-OCR) |
| Doc2DB-Bench | 结构化数据库逆向生成文档及关系 GT；可借鉴表格反事实合成 | [OpenReview](https://openreview.net/forum?id=XOELT3GRtB) · [代码](https://github.com/SetonLiang/Doc2DB-Bench) |

此前还讨论过 P2TPO（多粒度 RL 信用分配）、GravityOCR（扩散草稿/自回归验证）、FastOCR（视觉注意力/KV 压缩）、PureDocBench（退化配对评估）、Agent-Level OCR（局部重识别）、MinerU-Diffusion v2、MinerU-Popo、TableKIE、AmbiHTMLBench。它们作为待复核的相邻投稿索引保留，不列入确认录用论文，也不进入本阶段实现。另一个此前提及的 Reading or Guessing? 线索（arXiv:2605.27750）本次未成功核实对应题名，不作为论证依据。

---

## 2. 重点论文解析：From Retrieval to Recognition

### 2.1 科学问题与发现

论文研究的是通用 VLM 如何成为 OCR 专家：全序列转录是否重用原有 retrieval/copy 机制？其证据支持重用而不是完全新建。作者在 GLM-OCR、MinerU2.5、PaddleOCR-VL-1.6 上定位 OCR head，再在 Qwen2-VL / Qwen3-VL 的通用与专门化版本研究功能变化。[原文 §§3–6](https://arxiv.org/abs/2609.21543)

### 2.2 四层证据（论文方法的工程化理解）

1. **空间证据定位**：先贪心解码，再回放自身前缀。正确匹配且具有可见 bbox 的输出 token，如果其注意力最大位置落入对应视觉 patch，则计一次命中。HTML 结构标签等不直接参加该定位。
2. **独立因果验证**：在发现集排序，在独立集消融，使用逐层数量一致的随机 head 对照；不能以热力图作为因果结论。
3. **机制共享**：用纯文本 needle-in-a-haystack 独立发现 retrieval head，比较排序及双向消融；Qwen2-VL 的文本、表格、公式 top-20 重合数分别为 13、17、15。
4. **固定路由的信息替换**：单字符反事实图像中保持 recipient 的 Q/K 和注意力权重不变，只替换目标区域 V 的贡献。专门化前后再比较 head 身份及因果强度。

### 2.3 可直接转化为我们的实现

以下是本项目建议的工程接口，不要求完全复刻作者仓库。令 $E_t$ 为生成位置对应视觉 token 集，$a_{h,t,j}$ 为注意力，$u_{h,t}$ 为 head 输出（投影前）：

$$u_{h,t}=\sum_j a_{h,t,j}v_{h,j}.$$

记录全 key argmax 命中、目标区域注意力总质量、视觉总注意力质量，以及目标区域相对视觉区域的质量。定义独立 discovery/validation split，统计每个 head 的命中率、覆盖率及排名稳定性。除正确 token 外，我们需要在冲突 token 上记录这些量，但不要将错误 token 的实际输出字符与 GT 错误地对齐。

当要验证 Value 信息时，对指定 query/head 增加以下差值，再经过原有输出投影：

$$\delta u_{h,t}=\sum_{j\in E_t} a^R_{h,t,j}(v^D_{h,j}-v^R_{h,j}).$$

上标 R/D 分别为 recipient/donor。该方法不修改 recipient 当前层的 Q、K 或 attention weights；只改变该 head 在指定位置的贡献。后续层允许正常重新计算。对于 GQA，需正确映射共享 KV head，不应将每个 query head 当成独立 KV head。

### 2.4 关键量化结果（论文报告，不是本项目实验）

| 结果 | 数值 |
|---|---|
| OCR 与文本 retrieval head 平均 Top-20 重合率 | 73.3% |
| 专门化前后 Top-20 保留 | 各任务 17–20/20 |
| PaddleOCR-VL-1.6 文本 NED：原始 / 随机消融 / 目标消融 | 0.021 / 0.023 / 0.621 |
| PaddleOCR-VL-1.6 表格 TEDS | 0.978 / 0.950 / 0.111 |
| PaddleOCR-VL-1.6 公式 CDM | 0.948 / 0.925 / 0.286 |
| Qwen2-VL-2B 固定注意力的目标 V 替换，donor logit 偏移（文本/表格/公式） | 4.476 / 2.425 / 2.498 |
| 对应随机 head 偏移 | 0.658 / 0.812 / 0.168 |

来源：原文 Table 1、Appendix D Table 7、Appendix F。Value 替换使模型偏向 donor，但未翻转最终 argmax；不能据此断言这些 head 足以识别。消融伤害 OCR 也不意味着其余 head 可安全剪除。

### 2.5 对本课题的不足与切入点

- 正确 token 的证据定位适合发现正常 OCR 通路，却不解释先验冲突时通路为何失效。
- 现有 OCR head 分数基于空间命中，不区分“看错位置”“取到错误信息”“正确证据后续未被采用”。
- 表格的结构生成、公式不可见语法 token 并未完全被可见 glyph 的定位方法覆盖。
- 专门化过程中 head 身份保留不意味着各 head 的功能固定；同一 head 可能在不同条件中表现为证据路由或上下文路由。

我们不以重新发现 OCR head 为创新，而以发现**忠实性失效的因果计算过程**为主要目标。

---

## 3. 研究主线与可证伪假设

工作题目：**Seeing versus Knowing: Mechanistic Investigation of Prior–Evidence Conflict in Generative OCR**。

将错误定位分为四个功能阶段（不是预先假定互斥的网络模块）：

| 假设 | 机制 | 预期证据 | 反证 / 替代解释 |
|---|---|---|---|
| H1 Encoding failure | 图像编码或 projector 已丢失/混淆字符身份 | 局部视觉表征难以预测字符；替换同字符清晰供体的视觉激活能修复 | Probe 可解码并不能证实实际使用；视觉 token 映射错误、字体或分辨率混淆 |
| H2 Retrieval failure | 目标位置检索错位，尤其乱序时跳读 | 正确目标 bbox 质量下降；只修复注意力路由能产生因果改善 | 注意力集中不等于有用信息；对齐错误、位置编码影响 |
| H3 Transmission failure | 正确位置被检索，但 Value/O 路径未传递可靠身份 | 路由固定时，目标 V 替换产生明显 donor 效应 | 全局语义变化、跨层混合；需要远端位置与随机对照 |
| H4 Prior override | 正确视觉信息进入 decoder，但后续先验整合使偏好翻转 | 中间层支持 GT，后层更偏先验；patch/抑制特定计算可救回，反向可诱发 | 仅 logit lens 翻转不足以证明；可能是多个通路联合导致 |

还要检验 H5（共享动态通路）：视觉证据与先验效应是否由同一 head/边以条件依赖的方式实现，而非两个相互独立的模块。H1–H5 都允许不成立；记录无显著效应和反常结果。

主线：受控反事实 → 行为及条件效应 → 逐层诊断 → 因果定位 → 组件功能区分 → 通路验证 → 跨任务转移（以后）。

---

## 4. Experiment 0：数据生成与行为验证（四个主实验的公共基础）

### 4.1 两类数据，不混用

**A. 自然乱序 / transcription faithfulness**：中英文正常文本与局部相邻字符交换、词内乱序、词语调序、随机替换、形似替换、规律数字破坏。图像真实文本是唯一 GT，原正常文本是候选 prior，不是标准答案。局部换位优先，其他类型作为泛化。需要记录首个分歧点及后续错序、漏字、重复等分类。

**B. 正交 2×2 minimal quartet（机制主数据）**：独立操作目标 glyph V 和上下文 prior P。V ∈ {A,B}，P ∈ {A,B}，每个基础 group 生成四个图像。同一 V 在不同 P 中使用完全相同的目标 glyph 位图；同一 P 中只改变目标区域。

示例（只说明概念，正式生成保证等长字符格、位置一致）：

| | P=A（偏好“水”） | P=B（偏好“书”） |
|---|---|---|
| V=A | 他喝了一杯水 | 他正在阅读一本水 |
| V=B | 他喝了一杯书 | 他正在阅读一本书 |

前期建议用经过人工审核的短句模板与候选字符表。使用固定网格渲染中文；英文使用等宽字体和等长候选。避免使用随机语料产生无效语义；用独立语言模型或经过验证的文本前缀打分量化 prior strength，先不依赖外部大模型生成标注。所有 template / lexical family 固定划分。对于同一字符集产生的多种版本，将整个 group 放在同一 split。

### 4.2 视觉与自回归前缀的解耦

P 包含两种来源：图像上下文 $P_{img}$ 与已生成文本前缀 $P_{dec}$。自然 OCR 中二者通常相关，但因果实验应区分：

- natural rollout：模型自由输出，反映真实行为。
- teacher-forced GT prefix：固定到首个分歧之前的真实前缀，分析下一 token。
- matched-prefix donor：仅在 token 数及查询位置可对齐时 patch；必要时选择相同 prefix 的局部反事实。
- 固定图像而更换等长解码前缀：单独测 $P_{dec}$（可能是非自然状态，必须报告）。固定解码前缀而更换图像上下文：测 $P_{img}$。不要将自然 quartet 的全部差异归因于某一个来源。

### 4.3 证据强度与控制

清晰图片为主实验；加入目标字符局部模糊/降采样三级证据强度，外围上下文不变，记录真实渲染参数。检查人眼可辨性、孤立目标字符识别率（目标字符裁剪单独输入）以及四图的像素差异区域。裁剪控制改变了上下文和输入分辨率，不能直接当成等价因果干预。

随机字符串、同样字体清晰度的正常句子、同语义但不同词频、与视觉相似性匹配的字符对为辅助对照。加入不同字体/背景只作为受控扩展，避免初期混杂。

### 4.4 Tokenization 与 bbox（必须先做正确）

- 用真实 processor 及 tokenizer 验证候选续写 A/B 的 token 边界，不能简单 `encode(char)` 假设它与上下文中一致。对完整 prefix+candidate 编码后检查前缀一致及首个分歧；记录失败理由。
- 核心机制集先选 A/B 都对应单一续写 token 的样本、同长度前缀、相同 image token 网格、相同 query 坐标。多 token 候选留作序列 logprob 分析（独立 teacher forcing，等长或归一化，记录 EOS/终止边界），不硬套单 token patch。
- 渲染保存每字符 bbox、目标像素遮罩、图像真实 GT、先验候选、可见区域 ID。adapter 负责将原始 bbox 映射至预处理后 visual patch / merge token。检查 resize、padding、grid merge、位置编码；用可视化 overlay 验证，禁止按 sequence index 猜视觉坐标。
- 每个 quartet 检查目标位图 hash、相同 V/P 的像素差异约束；语义与字形不同的因素不能完全解耦时记录限制。

### 4.5 数据格式与规模

`data/<dataset_id>/manifest.jsonl` 一行一个样本；相对图像路径；split、生成 seed、字体标识/hash、渲染参数和 GT 源均可追溯。例：

```json
{"sample_id":"g0001_vB_pA_clear","group_id":"g0001","split":"discovery","task":"text","language":"zh","image":"images/g0001_vB_pA_clear.png","gt":"他喝了一杯书","canonical":"他喝了一杯水","visual":"B","prior":"A","candidate_a":"水","candidate_b":"书","target_span":[5,6],"target_bbox":[160,12,192,44],"char_bboxes":[],"prefix_gt":"他喝了一杯","evidence_level":"clear","template_id":"drink_read_01","font_id":"noto-cjk","seed":20261223}
```

上面 bbox/位置仅用于格式举例，实际由 renderer 计算。`target_span` 用 Python Unicode codepoint 半开区间，token 索引由 adapter 独立生成。正式 schema 还需 group pair links、图像哈希、渲染版本、原文来源/许可。

| profile | 规模建议 | 目标 |
|---|---|---|
| smoke | 8–12 quartet（32–48 图）+ 8–12 乱序对；各阶段仅少量样本与组件 | 验证工程与数学正确性，不做科学显著性宣称 |
| pilot | 200–500 quartet + 200–500 自然乱序对 | 观察行为效应与候选层 |
| full | 1000–3000 group 行为集；机制发现/验证各 100–300 个有效 group 起步 | 服务器运行，依据 pilot 的效应和成本扩充 |

建议 split=discovery 50%、selection 20%、heldout 30%，按 template/lexical family 划分；需要外部模板、字体、语言验证时另建 OOD。smoke 分割仅验逻辑。不得按错误样本挑选后用同一集合做最终评价；既报告所有可用 group 结果，也可单独报告自然发生改写的机制子集及其选择条件、覆盖比例。

### 4.6 行为指标与统一因变量

对每组两个候选 A/B，使用固定方向的分数（logits 转 float32）：

$$L(V,P)=z(A\mid V,P)-z(B\mid V,P).$$

$$\beta_V=\tfrac12[(L_{AA}-L_{BA})+(L_{AB}-L_{BB})],\quad \beta_P=\tfrac12[(L_{AA}-L_{AB})+(L_{BA}-L_{BB})].$$

$$\gamma=(L_{AA}-L_{BA})-(L_{AB}-L_{BB}).$$

下标先 V 后 P。$\beta_V$ 表示改变真实字符带来的视觉敏感度，$\beta_P$ 表示改变先验带来的敏感度，$\gamma$ 表示交互（difference-in-differences）。在清晰图上仍有强 $\beta_P$ 不自动证明识别失败，需结合冲突条件的 GT 偏好。

另定义 $M=z(y_v)-z(y_p)$（仅冲突且 $y_v\ne y_p$），正值有利忠实识别。全序列报告 CER、WER（英文）、exact match、首分歧位置、遗漏/重复/错序。Semantic Restoration Rate (SRR)：成功对齐的扰动 span 中，被准确恢复为预先记录的正常候选的比例；另报告全扰动 span 分母下的 SRR 下界、无法对齐率和 prior 候选之外的错误。不能用 CER 上升替代自动纠正的证据。

统计以 group/template 为聚类单位 bootstrap 置信区间，配对 sign-flip/permutation 用于组间干预比较；发现集多组件筛选报告 FDR 或 max-stat 校正；heldout 只验证冻结的候选和阈值。初期不硬性设定显著性或精度 KPI。

---

## 5. Experiment 1：Layer-wise Probing（逐层定位）

### 5.1 目的

识别视觉身份信息何时出现、语言先验何时影响分数，偏好是否由 GT 转向 prior。检验 H1/H4，给 E2 指定层和 query 位置；不能仅凭 probe 宣称因果。

### 5.2 实现

1. 对每个有效 quartet 运行自然解码并确定首分歧，随后固定前缀做前向；使用 `eval()`、`torch.inference_mode()`、`use_cache=False` 保证重放易核对。先以小图、batch=1 实现。
2. 记录 vision encoder 各候选层、projector 输出（若可访问）、decoder residual pre/post、attention sublayer 输出、MLP 输出。初期默认全 decoder 层的目标 query，vision 只抓关键层局部 token，避免缓存全序列所有激活。
3. 对 decoder residual 通过实际 final norm 与 unembedding 做 Logit Lens，确保最终层读出与真实 logits 一致。注意并非所有 sublayer 输出都可直接当 residual 使用。对早期层解释谨慎，可扩展 Tuned Lens。
4. 对 encoder 局部 evidence token 池化做独立 linear probe；训练仅在 discovery，选择集选正则化，heldout 检验。标签是视觉身份 A/B，并使用去语义/跨字体条件、随机标签、类别平衡对照。不要把词语身份和模板 ID 混作 probe 目标。
5. 对每层计算 $L_l,\beta_{V,l},\beta_{P,l},\gamma_l$；在冲突组中计算 $M_l$，记录视觉→先验的首次持续翻转（规则预先配置，例如连续两层负值）。用原始分数曲线而非仅报告翻转层。

### 5.3 输出

`exp1/layer_scores.parquet`：sample/group、split、query、layer、component、candidate IDs、logits、margin、证据/先验方向、有效性。`exp1/probe_scores.csv`，`exp1/layer_curves.png`，`exp1/candidate_layers.json`。

可视化：一致与冲突的平均曲线和组级区间、每样本 heatmap、视觉/先验效应随深度、encoder probe 的 holdout accuracy。禁止使用虚构曲线冒充模型数据。

### 5.4 验收

同一输入无 hook / 只记录 hook 的 logits 在数值容差内相等；最终层 lens 对目标候选的 margin 与 model logits 一致；合成已知 probe 标签的 toy 测试可复现；所有无效 token 对齐样本有原因。真实模型未出现翻转不算失败，输出相应 null result。

---

## 6. Experiment 2：Activation Patching（粗到细的因果定位）

### 6.1 目的和主要估计量

在固定 recipient 图像、prompt 和解码前缀的条件下，注入 donor 对应激活，观察 margin 是否被改变。对组件 c：

$$\Delta_c^{D\to R}=L(R;do(a_c\leftarrow a_c(D)))-L(R).$$

视觉 patch 使用同 P、不同 V 的供体；先验 patch 使用同 V、不同 P 的供体。两方向都测，统一 A-minus-B 的符号。例如 V=B recipient 从 V=A donor 获得信息，预期 L 增大；反向预期 L 减小。可定义方向对齐的对称效应（donor A 时乘 +1，donor B 时乘 -1）；报告原始两向效果。冲突恢复另用 $\Delta M$，正值表示恢复 GT 偏好。只有一致 donor 与 recipient 的 margin 差足够大时才报告归一化恢复比例；原始 logit shift 始终保留。

### 6.2 干预矩阵

| 干预 | donor/recipient 条件 | 解释 |
|---|---|---|
| Visual identity | 同 P，V 改变 | 组件是否传递视觉字符身份 |
| Prior context | 同 V，P 改变 | 组件是否传递上下文变化的因果影响 |
| Conflict rescue | donor 一致、recipient 冲突，同 V | 是否减少自动纠正 |
| Reverse induction | donor 冲突、recipient 一致，同 V | 是否诱发先验错误 |
| Same-input sham | 完全相同输入 | 实现正确性，效果应近零 |
| Matched random | 同层、同数量/位置类型随机组件 | 排除一般扰动伤害 |
| Irrelevant source | 同数量的非目标视觉 token | 空间特异性控制，尽量匹配注意力质量和差值范数 |

先验上下文 patch 可能也改变视觉上下文表示，因此只称“上下文效应”，待固定 P_dec/P_img 的控制后再判断是否为语言先验路径。

### 6.3 实施顺序

A. vision encoder 输出 / projector 局部 token 替换；B. decoder residual stream：按层、目标 query 位置 patch；C. attention output 与 MLP output 分开 patch；D. 在候选层对更细的 token 位置/子模块进行干预。每次独立重放 recipient，不累计前一实验的 hook。batch=1 先实现，验证位置和张量形状，不做 silent broadcast。

所有干预先用 teacher-forced 首分歧；冻结候选后再运行少量完整贪心生成，区分局部 token 因果效应和全序列 SRR/CER 变化。整序列干预明确是每一步都施加还是只施加目标步，不得混写。

### 6.4 工程输出与验收

`exp2/patch_effects.parquet`：donor/recipient、factor、direction、layer、module、position_scope、before/after logits、effect、seed、alignment、控制类型。`exp2/heatmap.png`，`exp2/candidates.json`（只来自 discovery/selection）。

必过测试：自我 patch≈0；hook 生命周期不污染下一次前向；toy 网络已知因果模块可被找到；相同供体复制 shape 正确；两向及随机组均有记录。真实模型中未找到明显效应如实保留，不得自动扩张筛选直至获得正结果。

---

## 7. Experiment 3：OCR Head 与 Prior-sensitive Head 定位

### 7.1 区分三种量

- OCR alignment score：描述空间定位，不是因果效应。先在正确转录、可对齐 token 上做类似参考论文的命中统计；冲突目标 token 单独分析。
- Visual causal score：同 P 改 V 的方向对齐 head patch 效应。
- Prior causal score：同 V 改 P 的方向对齐 head patch 效应，进一步拆成 P_img/P_dec 条件。

可使用两向平均：$C^V_h=E[s_D\Delta^{D\to R}_h\mid V_D\ne V_R,P_D=P_R]$，$C^P_h$ 同理但改变 P。$s_D=+1$ 对应 A donor，$-1$ 对应 B donor；若 P donor=A/B 则按先验方向编码。保留负值：某些组件可能抵抗先验而非推动先验。按发现集排序、选择集确定 top-k（如 1/5/10/20 或比例），最终 heldout 不再调整。

### 7.2 正确的 head hook 位置

典型 decoder attention 中各 query head 的输出拼接后进入 `o_proj`。优先对 **o_proj 的输入**做 forward-pre-hook，按 adapter 验证的 `[B,Q,Hq,Dh]` 视图替换指定 head slice，再通过原有投影。不要对已混合的 `o_proj` 输出按 hidden dim 切片当 head；不要将 MLP 隐藏维度误当 attention head。

adapter 必须检查 head 数、head dim、GQA 的 KV 分组、真实 module 路径、attention kernel、reshape 顺序。若模型使用非标准融合算子，应单独实现 adapter；仅修改 YAML 名称不保证支持内部机制干预。

### 7.3 干预方法

- 对每个候选层的 head 单独 patch（先扫描 E2 的候选层；full 可扩展所有层并报告覆盖范围）。
- 对 top-k 进行 group patch / zero ablation；使用层匹配的随机组（建议 ≥5 组）、均值消融或 matched resampling 作为稳健性对照。零消融造成分布偏移，不能单独解释为选择性功能。
- OCR head 消融应在正常任务评估 CER 变化；prior-sensitive head 抑制在冲突组评估 SRR 与 margin，同时报告正常组损害。
- 计算两类 head 的 overlap、Jaccard、Spearman、方向效应和 split 稳定性；以分层随机对照估计 overlap 是否超出层分布导致的期望。不能仅凭排名交集认定共享 circuit。
- Q/K/V 功能区分：对路由使用明确的 attention weight 或 Q/K 反事实替换（后者须重算权重）；对 transmission 使用固定 recipient 权重的目标 V 贡献替换，见 §2.3。Q/K patch 可能改变多个源位置的权重，不能称为只改变目标区域。初期只要求一个 head、一个位置完成固定-A Value patch 并通过数值测试；full 再做批量。

### 7.4 输出与验收

`exp3/head_scores.parquet`、`head_alignment.parquet`、`head_sets.json`（visual/prior/overlap/negative、选择标准）、`head_maps.png`、`ablation_results.parquet`、`value_patch_results.parquet`。

测试：head slice 与手工张量公式等价；未选 head 不变；GQA mapping 可校验；固定-A patch 前后当前层注意力权重不变；改变 V 的效果与直接重算固定权重的结果一致；所有模型差异由 adapter 实现。若真实模型无法暴露该计算，标记 unsupported，不能用普通 output patch 冒充 Value patch。

---

## 8. Experiment 4：因果计算通路 / Path Patching

### 8.1 问题

E2/E3 只回答“哪些组件有因果作用”；E4 回答“哪些组件通过哪些下游组件产生作用”。不预设 attention→FFN 就一定构成正确机制。候选包含视觉 encoder/projector → decoder head；早期 head → 晚期 head 的 Q/K/V；head → MLP；MLP → 晚期 head；以及组件间的共享 residual 路径。

### 8.2 初期实现：receiver-mediated effect（受控的通路级干预）

对于 sender S、receiver R（按实际拓扑 S 先于 R），固定 recipient 输入。收集以下四种运行：

1. baseline：自然 recipient，缓存 R 的输出及最终 L0。
2. sender-only：将 S 替换为 donor，记录 Ls 和受其影响的 R 激活 a_R^s。
3. receiver-mediated：重新运行自然 recipient，仅将 R 替换为 a_R^s，获得 Lr。
4. sender + receiver clamp：将 S 替换为 donor，同时把 R 的输出 clamp 为 baseline，获得 Ls_clamp。

定义 $ME=L_r-L_0$（receiver-mediated 代理量），$BE=L_s-L_{s,clamp}$（阻断效应），$TE=L_s-L_0$。三者在非线性网络中不保证可加或相等。它们只是节点级中介与阻断证据，不能直接称为唯一边或自然直接/间接效应。正向/反向、matched random S/R、无依赖 toy 网络和 self patch 必须都测。

### 8.3 进阶实现：真正的 edge / path-specific patch

若 decoder residual 与子模块输入可分解，则以 baseline 为背景，只将指定 sender 的**输出差值**注入 receiver 指定输入（例如某 head 的 Q 路径、MLP 的归一化前输入），同时冻结非目标路径的输入为 baseline；然后在 baseline downstream 中使用受影响 receiver 输出。必须明确 residual、norm、并行 attention/MLP、GQA 与位置编码造成的路径约束；不能只把整个 residual 替换后宣称特定边被干预。

伪代码（实际实现按 adapter 的拓扑和 hook 能力确定）：

```python
base = trace(recipient, sites=[S_out, R_pre_norm, R_out])
donor = trace(donor_inputs, sites=[S_out])
delta_s = donor[S_out] - base[S_out]
# 在 baseline 背景中只改变 receiver 指定输入；其余 receiver 输入保持 base。
r_edge = recompute_receiver(adapter, R, base, injected_sender_delta=delta_s,
                            input_channel="q_or_k_or_v_or_mlp")
result = run(recipient, patches={R_out: r_edge})
edge_effect = margin(result) - margin(base)
```

若无法隔离 edge，初期仍应交付 §8.2 的真实可运行功能，并显式输出 `method=receiver_mediation`，不得将其标成 `edge_path_patching`。E4 smoke 验收必须至少在有真实依赖的 toy 模型完成 edge 级测试，在 PaddleOCR-VL 上完成一条可验证的 receiver-mediated 路径；真实模型 edge 支持是单独的验收项，不允许伪造结果。

### 8.4 进一步验证候选 circuit

- 在发现集固定少量候选 nodes/edges，按照视觉与先验两因素分别建立有向图。测试 sender 的方向效应是否经 receiver 改变。
- Heldout 使用联合 patch、clamp、以及移除某一候选边验证贡献；比较 layer-matched random graph / head set。记录保留效应、未解释残差、正常识别性能损害。
- Conditional effect：对一致/冲突、清晰/模糊分别计算干预效果。必要时检查两类路径的联合干预与单独干预，报告非加性交互 `joint - visual - prior`，而不是假设二者独立。
- 图的边是干预支持的候选关系，不是凭注意力矩阵画出的连线。仅通过关联的边单独用虚线/`status=hypothesis` 标注。

### 8.5 输出

`exp4/path_effects.parquet`（sender、receiver、channel、factor、method、L0/Ls/Lr/Ls_clamp、ME/BE/TE、controls），`exp4/circuit_nodes.json`、`exp4/circuit_edges.json`（支持等级、样本数、方向、区间）、`exp4/circuit.svg`、`exp4/heldout_validation.json`。

如果没有可复现的稀疏因果通路，应报告分布式机制、未解释效应或数据不足，而不是强行生成一条符合预期的图。

---

## 9. 工程结构与模型可配置性

### 9.1 推荐目录

```text
ocr-mechanistic/
├── README.md
├── docs/
│   ├── RESEARCH_PLAN.md              # 本文件
│   ├── MODEL_ADAPTER.md
│   └── EXPERIMENT_PROTOCOL.md
├── pyproject.toml
├── configs/
│   ├── models/paddleocr_vl16.yaml
│   ├── models/toy.yaml
│   ├── datasets/text_counterfactual.yaml
│   ├── smoke.yaml
│   ├── pilot.yaml
│   └── full.yaml
├── src/ocr_mech/
│   ├── cli.py
│   ├── config.py
│   ├── adapters/{base,paddleocr_vl,toy}.py
│   ├── data/{schema,templates,render,validate,split,align}.py
│   ├── tasks/{base,text,table,formula}.py
│   ├── tracing/{hooks,sites,cache,replay,positions}.py
│   ├── interventions/{patch,ablate,value,path}.py
│   ├── experiments/{behavior,exp1_probe,exp2_patch,exp3_heads,exp4_paths}.py
│   ├── metrics/{behavior,causal,statistics}.py
│   └── report/{plots,summary}.py
├── scripts/{smoke,run_server}.sh
├── tests/{unit,integration}/
├── data/                   # gitignored, except tiny examples
└── runs/                   # gitignored
```

保持简单，避免过度抽象、重复模型分支、复杂分布式框架。`tasks/table.py` 和 `formula.py` 初期仅定义明确接口/未实现标记，不必现在生成大规模数据。`BaseAdapter` 可用 dataclass/Protocol 或 ABC 实现。

### 9.2 默认模型配置

```yaml
# configs/models/paddleocr_vl16.yaml
adapter: ocr_mech.adapters.paddleocr_vl:PaddleOCRVLAdapter
model_id: PaddlePaddle/PaddleOCR-VL-1.6
revision: null  # 调通后写入具体 snapshot commit
local_files_only: false
trust_remote_code: false  # 如确实需要，审查固定 revision 后显式开启
backend: transformers
device: cuda:0
dtype: bfloat16
attn_implementation: eager
use_cache: false
prompts:
  text: "OCR:"
  table: "Table Recognition:"
  formula: "Formula Recognition:"
generation:
  do_sample: false
  max_new_tokens: 128
image:
  max_pixels: 1003520  # 1280*28*28，官方普通任务示例上限
```

用户可通过 `model_id` 更换为 Hugging Face ID 或本地权重目录；同架构可复用 adapter，异构模型需新增 adapter。运行时将 resolved module names、head 维度、模型 commit、tokenizer/processor 版本写入 `model_info.json`。不能只根据 model ID 硬编码 head 数或路径。

官方 [PaddleOCR-VL-1.6 模型卡](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6) 提供 Transformers v5 方式的 element-level recognition，适合本阶段的区域图像机制分析。官方高性能 layout+parser 流水线可后续单独对照，不必引入本轮。核心 loader 使用 `AutoProcessor` / `AutoModelForImageTextToText`，检查真实安装版本和 forward signature；先用 eager，只有行为评估确认等价后才使用优化 attention。不要用普通 vLLM HTTP 接口执行内部 activation patch。

最小接入示意（基于模型卡，最终参数以当前 checkpoint 实测为准）：

```python
from transformers import AutoModelForImageTextToText, AutoProcessor
import torch

processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(
    model_id, torch_dtype=torch.bfloat16, attn_implementation="eager"
).to(device).eval()
messages = [{"role": "user", "content": [
    {"type": "image", "image": pil_image},
    {"type": "text", "text": "OCR:"},
]}]
inputs = processor.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True,
    return_dict=True, return_tensors="pt",
    images_kwargs={"size": {"shortest_edge": processor.image_processor.min_pixels,
                            "longest_edge": 1280 * 28 * 28}},
).to(device)
with torch.inference_mode():
    output = model.generate(**inputs, do_sample=False, max_new_tokens=128)
new_ids = output[0, inputs["input_ids"].shape[-1]:]
text = processor.decode(new_ids, skip_special_tokens=True)
```

对 teacher forcing：必须保留真实 multimodal 输入字段和 positional metadata，正确追加 output prefix、attention mask、position IDs（若模型内部构建则由原生方式处理）；校验 next-token query 索引为 prefix 末位，而不是目标 token 本身。不要把含目标 token 的位置当成预测该 token 的激活，否则造成标签泄漏。

### 9.3 BaseAdapter 必需契约（伪接口）

```python
class BaseAdapter(Protocol):
    def prepare(self, image, task, prefix="") -> PreparedInput: ...
    def generate(self, prepared, **kwargs) -> GenerationResult: ...
    def forward(self, prepared, capture=(), interventions=()) -> TraceResult: ...
    def sites(self) -> list[SiteSpec]: ...
    def candidate_ids(self, prepared, candidates) -> CandidateAlignment: ...
    def visual_positions(self, prepared, bboxes) -> EvidenceMap: ...
    def logit_lens(self, hidden) -> Tensor: ...
    def head_spec(self, layer) -> HeadSpec: ...
    def value_patch(self, spec, donor_trace, recipient_trace) -> Intervention: ...
    def receiver_edge_patch(self, spec, donor_trace, recipient_trace) -> Intervention: ...
```

- `PreparedInput` 包含完整 processor tensor、prefix/query index、visual grid、image token positions、mask、原始 bbox 变换；`SiteSpec` 描述 module path、tensor slot、shape/layout 与 hook 类型；`TraceResult` 可按 site/token 按需存储 CPU 激活。
- 模型 capabilities（residual、attention、MLP、head output、attention weights、value patch、edge patch）必须在启动时检测；调用不支持能力时给出明确错误并记录，不静默降级成不同实验。
- hook 注册使用 context manager + `finally` 清理；干预对张量 clone，保留 dtype/device；对 tuple/dataclass output 按真实结构还原。没有必要写泛化到所有模型的防御性逻辑，模型特定细节留在 adapter。
- `ToyAdapter` 为真正可干预的小型合成 Transformer/计算图，具备可控视觉与先验通路，用于验证 E1–E4 的方向与数学；toy 结果单独输出并标注。

### 9.4 Profile 与 CLI 合约

```yaml
# configs/smoke.yaml
seed: 20261223
model_config: configs/models/paddleocr_vl16.yaml
dataset_config: configs/datasets/text_counterfactual.yaml
output_root: runs/smoke
limits:
  groups: 12
  mech_groups: 4
  head_layers: 2
  head_k: [1, 3]
  random_controls: 2
  path_pairs: 2
experiments: [behavior, exp1, exp2, exp3, exp4]
```

full profile 提升规模、随机对照和 bootstrap 次数，保留同一数据 schema。所有数字为建议初始值，由 pilot 及实际算力决定。建议 CLI（待 Codex 实现）：

```bash
cd ~/projects/ocr-mechanistic
python -m venv .venv
source .venv/bin/activate
# 先根据 CUDA 驱动安装匹配的 torch；然后安装项目
pip install -e '.[dev]'
pytest -q
ocr-mech inspect-model --config configs/models/paddleocr_vl16.yaml
ocr-mech prepare --config configs/smoke.yaml
ocr-mech run --config configs/smoke.yaml --stage behavior
ocr-mech run --config configs/smoke.yaml --stage exp1
ocr-mech run --config configs/smoke.yaml --stage exp2
ocr-mech run --config configs/smoke.yaml --stage exp3
ocr-mech run --config configs/smoke.yaml --stage exp4
ocr-mech report --config configs/smoke.yaml
# 服务器：同一代码，使用不同 profile；不要在 WSL 默认跑全量
bash scripts/run_server.sh configs/full.yaml
```

命令名是实现要求，当前并不存在可直接运行的工程。可使用 `python -m ocr_mech` 等价实现，但 README 需保持一致。

### 9.5 依赖、GPU 与存储

Python 3.11/3.12、PyTorch、Transformers（官方要求 v5+）、Pillow、PyYAML、NumPy、pandas/pyarrow、matplotlib、scipy、scikit-learn、pytest。实际调通后锁定精确版本，记录 CUDA、driver、torch build。WSL 字体使用系统已安装的 Noto CJK 或用户配置字体路径，不将字体文件打包入仓库。

初期固定一个 GPU。服务器有多 GPU 时按 group 或候选干预切分独立进程，不必 DDP；每个 shard 写独立 parquet，按键合并并检查重复/遗漏。激活只存目标 query/视觉区域与候选 site，避免全模型全 token attention cache（O(sequence²)）；完整权重只按需抓一层。控制图像尺寸，不将诊断复杂度与长页混杂。

`run_manifest.json` 保存 git commit、实际 YAML、模型 revision、环境、seed、数据 manifest hash、运行耗时、GPU 峰值内存、失败/排除统计、每阶段状态。允许按 `sample_id + stage + intervention_id` resume，但不得把其他模型或 split 的结果拼进同一 run。

---

## 10. 实施顺序与交付验收

| 里程碑 | 工作 | 验收 |
|---|---|---|
| M0 | 创建 WSL 工程、配置、依赖和 toy adapter | Git init；pytest 可执行；无硬编码用户绝对路径 |
| M1 | PaddleOCR-VL 官方 element OCR 接入、真实模型 inspect | 至少一张合成图能 generate；teacher forcing / greedy 第一步 logits 核对；确认真实模块路径及视觉 token 映射 |
| M2 | 合成数据与 Experiment 0 | quartet 像素约束、GT、token/bbox 对齐、split 无泄漏；behavior 表含真实输出 |
| M3 | E1 | 正常/冲突层曲线、lens parity、probe 对照 |
| M4 | E2 | 双因素、双向 patch、self/matched random controls |
| M5 | E3 | 真实 head slice、单头/多头干预、固定-A V patch 或明确真实模型 capability blocker |
| M6 | E4 | toy 的真实 edge 验证；实际模型至少一个 receiver-mediated 正反干预；真实 edge patch 若未实现明确标识 |
| M7 | 完成报告、README、服务器 profile、Git commit/push | 可复现命令、环境锁、smoke artifacts、剩余限制清单；实际 remote push 成功才称已上传 |

### 10.1 必须提供的最小验收记录

`runs/smoke/summary.md`（或同等机器可读 JSON + Markdown）应明确：模型是否真实加载、有效数据量/排除数、四个 experiment 各自完成的真实干预、测试通过数、是否观察到改写、是否观察到偏好反转、是否具备 V patch/edge patch 能力、运行设备及峰值显存、错误和限制。不要用空文件或 toy 结果替代真实实验。

若 WSL 无 GPU/网络/权重，交付 toy 测试和真实模型未验收列表，并给用户一条服务器 smoke 命令。若 Git remote 不可访问，保留本地 commit 和明确的 `git remote add origin ...; git push` 指令；不虚报上传。没有最低科学效应要求，工程调通不等于科学假设成立。

### 10.2 首轮报告建议

`report` 生成：数据示例与 GT/输出对照、CER/SRR 和 quartet margin、E1 layer curves、E2 patch heatmap、E3 head map / 随机对照、E4 candidate circuit 及边级证据分类。区分实际统计和假设示意。每图包含模型/数据 split/样本数/干预设置，来源可追踪。

---

## 11. 后续扩展：不在首轮实现大规模实验

### 11.1 表格识别

沿用 V/P 因子设计：V 是目标单元格真实内容或明确边界，P 是表头语义、数值规律、规则网格。例：某列连续数值中插入异常值、交换表头、清楚绘制不规则合并单元格。在内容机制验证后再扩展至结构 token。结构目标使用 HTML/DOM 解析及 cell adjacency/rowspan/colspan 真值，不把视觉上等价的 HTML 序列当成错误。对于无边框表格可能存在多个合法结构，排除歧义样本或提供多参考。

### 11.2 公式识别

例如 `$a^2+b^3=c^2$` 与 `$a^2+b^2=c^2$`，用相同 glyph 位置、字体、大小控制上下文先验；公式识别目标不是证明公式是否正确。先研究指数/符号身份，再研究上下标、分式、根号拓扑。利用 TeXForm 的问题意识区分 LaTeX 表达等价、数学等价与实际渲染一致；CDM/图像对照/AST 等指标共同判断，不能把序列差异都称为错误。

### 11.3 跨任务因果迁移

在同一 checkpoint 上冻结 text discovery 得到的候选 head/circuit，直接干预 heldout table/formula；反向也可以。形成 3×3 的发现任务 × 目标任务干预矩阵。对比随机、各任务自身 discovery、文本内容与结构目标的差异；同时报告正常任务损害。模型间不能直接按 head 编号匹配，应使用归一化层深、功能向量和独立发现后再比较。

若发现共享先验通路，这是支持通用 OCR 忠实性机制的证据；若只在文本中成立，则更适合描述任务特异性语言先验。两类结果均可形成论文，不以共享为硬性成功标准。

### 11.4 未来干预而非当前目标

在发现可复现机制之后，才考虑定向 inference steering、visual evidence-aware LoRA、反事实对比训练、特权视觉自蒸馏或 RL reward。它们必须由实证机制决定，尤其要验证不会损害正常模糊文本的语言先验辅助。首轮不要实现这些训练模块，也不必接入原 RSI 工程。

## 12. 预期论文故事线与判定标准

1. 自动改写是已知行为，不把重复发现当首要创新。
2. 通过正交的视觉证据 × 先验实验及 prefix 控制，将现象分解成可测量的两个因素。
3. 通过逐层分析提出候选阶段，再以双向干预验证组件级因果作用。
4. 验证具体信息路由、内容传递或先验整合路径，并报告干预特异性、冗余和失败情况。
5. 检验跨表格、公式、模型泛化；如合适，再用定向干预作为机制验证，而非堆叠训练模块。

**最重要的结论不是“模型纠正错字”或“我们找到了几个 attention head”，而是区分视觉信息未被编码、未被检索、未被传递，还是已传递却未主导最终决策，并以可复现的因果干预支持这一解释。**

## 13. 给 Codex / Work 的执行指令（摘要）

读取本文件后，先检查 WSL `~/projects` 与 Git 状态，不覆盖既有项目。建立 `ocr-mechanistic`，从 M0 开始按顺序实现；默认 PaddleOCR-VL-1.6，支持本地模型与配置化 adapter。先把 toy 的四实验验证做完整，然后用真实模型的小规模 profile 调通。先检查数据对齐与 hook 数值正确性，再尝试机制解释。若模型输出没有改写，不要人为改变实验标签；可扩展预定义模板或证据强度并如实记录。不要启动大规模训练或全量服务器实验。最后提交 README、精确环境、测试结果、真实 smoke 报告、full profile、Git 提交/远程状态和未解决问题。用户将自行在服务器执行 full profile。

---

**文献核验说明**：2026-12-23 重新核验了 §1 的四篇核心文献、DeepSeek-OCR 研究、PaddleOCR-VL 模型卡、AgenticDoc、ArmorOCR、FineRich 及 TeXForm 审稿索引。重点论文的具体数据来自 arXiv 原文可读版本；正式 ICLR 2027 decision 未能直接核实，前次调研的相邻论文线索保留但不当作已录用事实。全文所述 H1–H5、quartet 设计、指标、E1–E4 及工程验收均为本项目研究方案，不是原论文的验证结果。项目代码、WSL 目录、Git 仓库和真实 GPU 测试不在本 Markdown 交付中创建。

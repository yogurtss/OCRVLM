# ICLR 2027 的 OCR 论文对这条研究路线意味着什么

2026-12-26 · [题名清单与原论坛](records/2026-12-26-iclr-ocr.csv) · [本仓库方法与实验复核](records/2026-12-26-frozen-ocr.md) · [之前的跨领域调研](ICLR27_RESEARCH_REVIEW.md)

**核心问题是，冻结模型以后，怎样判断一次局部重读值得覆盖原转录？** 同一模型可能在清晰的例外上过度依赖常识，在缺笔的手写字上又恰好靠常识读对。把这两个方向分开，直接量化正确内容的损失。三类任务共用判定流程，允许对象不同。OCR 验证一个字或一个词，表格验证一条边或一组同属的格子，公式验证带作用域的符号关系。单独测词法、结构、格式和预算。

[ICLR 2027 官方评审指南](https://iclr.cc/Conferences/2027/ReviewerGuidelines)要求辨明工作目标、与已有工作的关系、论断是否有证据支撑、技术正确性、复现性和知识增量，也明确说明价值可以来自可信的新发现，未要求刷新榜首。因此下文把评审意见落实为一组可证伪的问题。每一项优先级是对这个仓库的建议。

## 1　样本与证据边界

[官方日程](https://iclr.cc/Conferences/2027/Dates)列出的主会决定日是 2026-12-16。能复算的 [Paper Copilot 年度索引](https://huggingface.co/datasets/papercopilot/paperlists/tree/main/iclr) 是早期快照，2027 状态只有 Active、Withdraw 和 Desk Reject。直接读取 OpenReview 全量决定和部分论坛失败。下文按三类证据分别标注方法公开稿、评审讨论镜像、仅索引摘要。只有作者明确声明时才称为“作者注明录用”。镜像可能缺少后续修订，初评、撤稿、桌拒都不能推断审稿人的动机。

- 按 main 和论坛 ID 去重后，2026 年 19,814 篇里有 7 篇命中窄标题词表，2027 年 42,762 篇里有 26 篇，约为每万篇 3.5 和 6.1 篇。2027 年包含 17 篇 Active、5 篇撤稿、4 篇桌拒。小样本包含场景文字、低资源语言和视频 OCR，遗漏用专有名词命名的工作。它只衡量这些题名的能见度。两年评分尺度也有差异。
- 同一词表按下方正则、不区分大小写，2027 原始命中 27 条，人工排除云去除 GeoCR（ezxqO1qsZD）。另用标题或摘要扩检 optical character recognition、OCR、手写、公式、表格、文档解析等，筛出 133 条候选，含使用 OCR 评价图片生成的工作。下文再定向读相邻的重读、裁剪与机制论文。未将扩检数计入窄标题统计。
- [逐条 CSV](records/2026-12-26-iclr-ocr.csv)只保存论坛、标题、快照状态与分数。原始 JSON 的 SHA-256 前 16 位分别为 `92018ba2d5ed6996` 和 `1e4bba7ea82cda92`。重新下载滚动索引可能不同。

```python
import json, re
from pathlib import Path

title = re.compile(
    r"\b(?:[A-Za-z0-9]*OCR|document parsing|scene text recognition|text recognition|"
    r"table recognition|table structure recognition|formula recognition|formula normalization|"
    r"math(?:ematical)? expression recognition)\b", re.I
)
for year in [2026, 2027]:
    pool = json.loads(Path(f"iclr{year}.json").read_text())
    main = {r["id"]: r for r in pool if r["track"] == "main"}
    hits = [r for k, r in main.items() if k != "ezxqO1qsZD" and title.search(r["title"])]
    print(year, len(main), len(hits))
```

## 2　最接近的工作和仍有空间的部分

| 工作与证据 | 具体设计 | 对我们的约束 |
|---|---|---|
| [From Retrieval to Recognition](https://arxiv.org/html/2609.21543v1)，正文 | 对 GLM-OCR、MinerU2.5、PaddleOCR-VL-1.6 定位稀疏 OCR 头，与通用 VLM 的检索和复制头比较，验证留出样本上的干预。表格的内容读取与结构标记有任务边界。 | “多个任务都能找到 OCR 头”很难单独成立为贡献。保留内容字与结构 token 分层，控制同层同规模替代头，测对异常与正常的双向作用。 |
| [SceneFaith](https://arxiv.org/abs/2609.34781)，公开稿 | 对 781 个生成场景分开记录忠实、常识改写与其他错误，改变背景或模糊目标。 | 更换前景符号、保持上下文不变的配对图很适合证伪。真实手写、原生文档、实拍照片承担效用验证。 |
| [One Glyph, Many Tokens](https://openreview.net/forum?id=REROni49jT)，索引摘要 | 一个字形对应多个生成 token，提出改变输出单元的适配。 | 固定权重时，比较到左右锚点对齐的完整串，单列改写前后 BPE 长度和等价序列。文本的换位不能拆成两次互相冲突的单字修正。 |
| [P2TPO](https://arxiv.org/abs/2610.21979)，公开稿 | 通过参考块对齐，将整页训练的信用分到有错的跨度和缺失边界。 | 评估时显式统计插入、删除、遗漏。推理时没有参考块，必须从原输出和图像恢复候选与位置，单报给定候选的上界。 |
| [AgenticDoc](https://arxiv.org/abs/2612.34107)，作者注明录用 | 训练输入增强策略，在多个解析器上验证清晰和退化文档，包含未参与反馈的解析器。 | 冻结识别器不代表完整系统免训练。我们优先选择无需额外训练的操作，用不同模型检验校验规则的转移能力。 |
| [FastOCR](https://acceptodds.com/papers/iclr2027-26251) 与 [VTD](https://acceptodds.com/papers/iclr2027-7508)，摘要及评审 | 前者利用阅读位置的短程连续性动态读取视觉缓存，后者把另一套 OCR 的可见文字加入草稿树。 | 共享前缀和批量验证只是实现手段。保分加速验证是否等价于原始贪心，提分算法验证哪次偏离贪心确实值得。 |
| [复杂表格跨格后训练](https://openreview.net/forum?id=54SjvUzNub)、[OCR 忠实度蒸馏](https://openreview.net/forum?id=mxZNlWMech)、[ReRank-TTA](https://openreview.net/forum?id=JXDIsVfeSM)，撤稿快照摘要 | 分别探索跨格 SFT 与偏好训练、门控蒸馏、用候选排序更新识别器。 | 均属需要更新参数的参照。撤稿不证明技术无效。保留为未来训练对照，本轮不启用。 |
| [EPI](https://openreview.net/forum?id=wUPZYpXflD)，桌拒快照摘要 | 同时预测动作带来的收益、损害和成本，并可回退。 | 只提出“筛选难例、重试、回退”缺少区分度。要证明可定位的视觉干预在相同候选池上提供额外信息。 |

同样需要正面比较会议以外的相邻工作。[GRC](https://arxiv.org/abs/2603.19790) 已有多视角一致性和风险控制，允许拒答。这里每张图都需要输出，拒绝编辑时仍按基线计分。[CaL-VCD](https://arxiv.org/abs/2612.16828) 已有候选级别的局部视觉扰动。我们能检验的增量是完整跨度、同面积错位对照、干预后其余内容保持，以及额外计算是否值得。[古希腊文 OCR 分析](https://arxiv.org/abs/2605.27750) 提醒，即使答案错了模型也可能仍然依赖图像。一个被遮挡影响的候选不能直接当成正确答案。

### 贴近本次实现的竞争路线

| 已经有人做了什么 | 本仓库必须多回答的问题 |
|---|---|
| [AttWarp，ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/288b63aa98084366c4536ba0574a0f22-Abstract-Conference.html)已提出用注意力引导坐标变换，保持整图视野，冻结模型再读。[Zoom Where the Answer Looks](https://arxiv.org/abs/2610.32664)利用高分辨率与答案监督蒸馏定位能力。 | `focus` 沿用前期定位头，取两个候选第一次分歧时的查询，检验完整编辑前后分值。至少比较等像素镜像放大、同面积遮挡、单步与完整串分，以及能否把改善保留到自由输出。注意力放大本身已有先例。 |
| [FaithC4](https://aclanthology.org/2026.findings-emnlp.1368/) 已比较 15 个系统在多语扰动文档上的忠实性。[GAD-RL](https://openreview.net/forum?id=mxZNlWMech) 用参考转录辅助冻结教师，为学生提供自适应监督，属撤稿快照摘要。 | 能否在推理时不用真值和已知错误位置，保留用户真的写错的字，同时不伤害原本读对的字？评分对照人工抄录的原文。 |
| [Consensus Entropy](https://arxiv.org/abs/2504.11101) 已用模型间一致性选 OCR 输出和路由。[混合 CTC 与注意力识别](https://link.springer.com/article/10.1007/s44443-026-00970-6)已有对候选加权重排的做法。 | 不能把增加一台小识别器或相加 log 分数当主要创新。报告同一批分歧上，直接替换、单个分数、同编辑数排序、简单相加和局部干预分别做对了什么。若局部干预只等价于提高阈值，采用阈值。 |
| [When Transcript Supervision Cannot Locate Characters](https://openreview.net/forum?id=58b0QVfrVP) 提醒 CTC 峰和字符物理分界可能不同，属桌拒快照摘要。[ArmorOCR](https://openreview.net/forum?id=NYbFznej32) 关注定位及识别，属索引摘要。 | 将帧峰作为区域提议。测相同面积的远端模糊、相同墨量的错位对照、窗口轻微平移，保留错位和失败例。CTC 对自己定位的区域敏感是预期现象，只有跨读者与真实正确率的证据能加强解释。 |
| [LATTE](https://arxiv.org/abs/2409.14201) 通过重渲染差异定位和迭代修正表格、公式。[CDM](https://openaccess.thecvf.com/content/CVPR2025/papers/Wang_Image_Over_Text_Transforming_Formula_Recognition_Evaluation_with_Character_Detection_CVPR_2025_paper.pdf) 用字符和位置比较公式。 | 将渲染器限定于可解析、可验证的局部关系。另用不同实现评价，保留原式指标、错位、真值解析失败和标签编号。不能让提议渲染器给自己的输出打最终分。 |
| [SimDocBench](https://openreview.net/forum?id=5UFVwvhO90) 将源图、渲染和采集退化分开，[MinerU-Popo](https://openreview.net/forum?id=gMfxmiT9jQ) 研究页间逻辑恢复，均据索引摘要，后者为撤稿快照。 | 同文档清晰和实拍按组配对。当前已知框裁图只评区域识别。恢复跨页表格和段落连续性是另一项任务，块级 TEDS 无法支持这类结论。 |

### 影响最终研究问题的六个先例

把“受什么启发”和“我们要多回答什么”放在一起看。这里最有区分度的是一次**有反向预测的邻字干预**。对“构｜买”和“购买”，在右边的“买”字上做视觉干预。再找原文合词、人工修订分开的相反方向，以及两边都单字的例子。分开测首步和对齐到同一后文的分数。完整结果与失败例见[实验记录](records/2026-12-26-frozen-ocr.md)。

1. [One Glyph, Many Tokens](https://openreview.net/forum?id=REROni49jT) 的索引摘要讨论一个字形必须经历多次输出决策的情况，借助转录监督调整词表表示和预测头。我们的 202 处自然对照中每个争议字都可以单独用一个 ID 表示。区别出现在与别的字一起编码时。词频、词表以及字形难度仍可能相关。最值得报告的是相同字符串和相同目标字像素下，干预另一个共同字符产生的方向反转。未取得该投稿的完整终稿，不能断言它未做过相关实验。
2. [Do VLMs Read or Rewrite?](https://arxiv.org/html/2607.21617v1) 已有系统的忠实度测试，并在 Qwen3-VL-4B 上追踪过末层前馈表征同原词的相似性。我们能补充自然手写、准确定位到改写位置的自由输出、单次查询的视觉边干预和分词负对照。相似性和边干预各自回答的问题不同。
3. [PAR，ACL 2026](https://aclanthology.org/2026.acl-long.1065/) 已使用熟悉文本的刻意扰动、旋转位置编码的相位扰动和选择性视觉注意力再分配。在本文场景中，额外视觉注意力可能帮助某个竞争词同时读取后续字。盲目增加视觉权重缺少方向保证。投稿前应在相同解码器上比较可移植的 PAR 实现，本轮没有完成这项跨论文复现。
4. [Where Vision Becomes Text](https://arxiv.org/html/2602.22918v1) 通过残差流干预发现，不同模型的关键 OCR 层可以不同。不要把 Paddle 的层号移植到另一架构。可迁移的检验是交换合词方向、改变旁侧像素、追踪候选符号与目标上的风险。
5. [Vieira 等，ICML 2025](https://proceedings.mlr.press/v267/vieira25a.html) 讨论精确和近似的 token 模型到字符模型转换。[EMNLP 2024 的分词与惊奇度研究](https://aclanthology.org/2024.emnlp-main.1032/)和 [Phan 等，ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/5ed5c3c846f684a54975ad7a2525199f-Abstract-Conference.html)分别提供字符串和字节概率的参照。本仓库的 `right_context` 只汇总下一步的首字符，`cover_lines` 固定共同前缀，汇总到达分歧和右邻的多步路径。为速度限制为单个 token 能完整解码的 Unicode 字符串，限制待展开的历史数。新意在于用视觉位置干预测出不同终点的影响，并验证哪一类原读会被误改。
6. [Lesci 等，ACL 2025](https://aclanthology.org/2025.acl-long.1374/) 利用子词加入词表的排名阈值做断点回归，估计入表对字符串概率的影响。本文没有随机化训练词表。固定一台模型，只能识别该模型对邻字像素干预的响应，不能从 19/20 的相关性推断更换 tokenizer 必然改善 OCR。反向合词和原文正确组恰好可以检验这两种论断的区别。

这组工作共同提示，直接沿用已有的局部扰动、对齐或路径求和完全合理。贡献需要落到过去证据区分不了的情形。若自然图里语义不变的邻字能左右当前竞争，但修复分支与简单联合重排相当，就把前者写成主要发现，后者写成有适用范围的工程方案。

[Reading or Guessing?](https://arxiv.org/abs/2605.27750) 比较古希腊文 OCR 的传统引擎和 VLM，观察到后者即便出错仍可能十分流畅。这里的人工原文和修订配对允许把“语言上合理”落实到具体位置。只对错例分析会夸大影响，需要同时观察两边都用单字、反向合词、原读正确与本来就可能看错的字形。

### 候选重组的直接前身

[NIST 的 ROVER](https://www.nist.gov/publications/post-processing-system-yield-reduced-word-error-rates-recognizer-output-voting-error)在语音识别里用投票与重打分整合多个系统的转录。[Lund 的历史文档 OCR 研究](https://scholarsarchive.byu.edu/etd/4024/)已经从字符对齐创建竞争词的候选图，同时保留拆分和合并两种读法，比较多引擎及多种二值化。[Dong 和 Smith，ACL 2018](https://aclanthology.org/P18-1220/)也利用多份重复文本训练纠错模型并解码共识。[OCR 后处理综述](https://adammo12.github.io/adamjatowt/cs21.pdf#page=7)梳理了生成、对齐、选择三步。

因此“两台 OCR、对齐分歧、组成新串”有明确前史。本文沿用这个框架，把判断依据落在三个可观察量上。两边第一个不同的 token 到了哪一个字，改变共同右邻的像素对它们有何不同影响，向右读完整段后哪些已有正确转录得以保留。方法保留可逆的原生编码，使用同一图像上的 VLM 与单调路径分。每处改动还要在其他分歧的不同取值下都占优，这条限制的价值可以用同池直接取最高分和整行二选一检验。

**现有结果限制了投稿主张。** 在 1.8 的六份开发清单上，从首步换到完整计分有 18 行决定改变，13 行首步至少一边还没覆盖完整分歧。相同门槛的整行基线已能达到相近 CER。183 条追加行中，完整分与首步只有一行输出不同。在机制启发的新版本中，1.8 用 726 条开发行按可见前缀汇总，相对只取同一终点的原生路径仅 6 行变化。再固定规则读新的 192 行，两者输出相同，简单整行重排甚至更好。1.6 有 4 行受益，Ovis 的原始 CER 仍以整行重排占优。论文可以把“何时不能凭第一步判断读到了哪个字”写成发现，把减少误改写成需要跨模型、跨数据复验的推理收益。单纯把多上下文取最小值命名成全新范式说服力很弱。[实测与反例](records/2026-12-26-frozen-ocr.md)

## 3　公开评审实际在追问什么

下表只归纳能定位到的评论。每一行对应一次实验选择，不能据此预测某个关键词的录用概率。

| 评审样本 | 得到肯定的部分与具体质疑 | 对应实验 |
|---|---|---|
| [TeXForm](https://acceptodds.com/papers/iclr2027-32913) | 跨数据集、跨渲染器的验证有价值。审稿人追问常规解析重写流程的新意，以及同一例是否同时安全且规范。 | 并列原始编辑率、保守 token 指标、渲染树和服务器 CDM。展示不同口径结论翻转的例子，列出解析失败分母。 |
| [Dianjin-DocBench](https://acceptodds.com/papers/iclr2027-16921) | 原始碎片和重组结果两层标注方便定位错误。均分可能被一个图像项支配，评审追问数据开放、质控和不确定性。 | 禁止以混合总分掩盖任务退化。表格同时报 TEDS、TEDS-S 和网格合法性，正文报数字串，公式报作用域。 |
| [PureDocBench](https://acceptodds.com/papers/iclr2027-1093) | 同源配对可以控制内容。评审要求说明和 Real5 等已有测试相比，能识别什么新的失败，并核验自然分布。 | 同源清晰与实拍按文档配对。生成图只解释机制，真实域单独统计。 |
| [Chronicles-OCR](https://acceptodds.com/papers/iclr2027-480) | 问题涉及真实历史文献，评审担心固定提示、标签格式和闭源材料阻碍复现。 | 固定所有主比较的官方提示，额外报告提示敏感性，公开抽样脚本和来源版本。 |
| [AgenticDoc](https://acceptodds.com/papers/iclr2027-3739) | 评审认可同时评估退化与清晰输入。追问既有自适应复原工作、模块增益和包含解析器的总开销，作者补充了联合计时。 | 清晰集回退率与困难集收益是并列终点。按来源、任务和长度报告总时延。 |
| [FastOCR](https://acceptodds.com/papers/iclr2027-26251)、[GravityOCR](https://acceptodds.com/papers/iclr2027-19918)、[VTD](https://acceptodds.com/papers/iclr2027-7508) | 分解速度来源有价值。评审质疑用理论注意力开销代替实测、不同引擎的 MTP 对照、忽略外部 OCR 草稿成本和既有 TiDAR 的相似性。 | 计入原读、候选、校验、失败回退。对齐引擎、批量、长度、视觉 token 和上限。与同预算的单次高分辨率及重复读取并排。 |
| [CARE](https://acceptodds.com/papers/iclr2027-2009)、[P-GVAR](https://acceptodds.com/papers/iclr2027-24414) | 成对比较立即提交与重检受到肯定。只证明重检有用、缺少清晰仲裁规则或不能保留有益上下文，仍会遭到质疑。 | 比较换不换、是否有更好候选和能否选中。固定候选比较纯似然、同票数、局部信号、错位信号、组合、带标签上界。 |
| [Near Miss](https://acceptodds.com/papers/iclr2027-43430)、[Crop-and-Zoom](https://acceptodds.com/papers/iclr2027-8427) | 增加像素和调用次数本身就会获益，工具是否看对地方需要错位对照。 | 在同图相同面积上改变扰动位置。记录工具额外看过多少像素与 token。多次小调用与一次大调用的延迟仍需分列。 |
| [SAVE](https://acceptodds.com/papers/iclr2027-10762)、[RECAP](https://acceptodds.com/papers/iclr2027-20449) | 主动披露跨零区间受到肯定。开发阈值和最终比较共用测试集受到质疑。 | 本地所有结果均为开发诊断。进入服务器前冻结规则和数据，按文档成对重采样。 |
| [Encoded but Unused](https://acceptodds.com/papers/iclr2027-15356)、[HT-SCD](https://acceptodds.com/papers/iclr2027-13131) | 加噪后残余证据不可知，多层启发式之间的交互难以复现。 | 模糊分数只解释为模型对扰动的响应。给出每个候选的具体计算、回退原因和移除每一步的对照。 |
| [Semantic Re-Focus](https://acceptodds.com/papers/iclr2027-41325) | 随机图消融、主动报告无提升的分组受到肯定。评审追问校准样本来源、模块是否互补。作者回复给出配对区间和检验，区间仍跨零。 | 定位头来自何处、如何选定都需可追溯。比较正确定位与错位、简单提阈值与额外成像，报告原读正确变错的绝对数和分母。 |
| [VE-LC](https://acceptodds.com/papers/iclr2027-39945) | 评审要求将训练方法与免训练方法分列，解释对比是否公平。 | 同一条推理规则分别报告仅 Paddle、额外冻结 OCR、更新权重三种成本。本轮前两种有实测，训练路线只作相关工作。 |

## 4　行业走向与取舍

- [PaddleOCR-VL-1.8 模型卡](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8)保留两阶段和 0.9B 识别器规模，PP-DocLayoutV4 强调四边形区域、形变矫正和阅读顺序。先做 1.8 的 GT 区域识别能隔离解码器影响，整页上要再区分漏检、裁错、识别和排序。
- [1.8 技术报告第 3 节](https://arxiv.org/html/2612.04209v1)提供了更直接的对照。训练标签修复已按字形、大小写、重复、顺序等错误拆分验收。表格检查网格、配对符号与图中文字，公式修复后抽查重渲染的一致性。将这些约束用在冻结推理中有工程价值。研究上还需证明没有参考答案时如何定位分歧、估算风险、保证其余部分不变。[PaddleX 的表格转换](https://raw.githubusercontent.com/PaddlePaddle/PaddleX/develop/paddlex/inference/pipelines/paddleocr_vl/utils.py)还解释了双向合并格上边和左边的 `xcel`。评测对称支持该写法，避免把解析器差异记作方法收益。
- [Real5-OmniDocBench](https://huggingface.co/datasets/PaddlePaddle/Real5-OmniDocBench)提供与数字页同源的屏幕实拍图。本轮先取 36 个真实区域，再取 32 个不同的配对区域，验证原文相同时的成像影响。移除周期干扰的[频域陷波](https://docs.opencv.org/4.9.0/d2/d0b/tutorial_periodic_noise_removing_filter.html)是经典手段。可检验的算法问题是与移位滤波对照相比，恢复过程是否足以支持某个字符变更，以及是否能避免整图重读带来的附带错误。
- [HunyuanOCR-1.5](https://arxiv.org/abs/2607.04884)同时追求保持分布的草稿加速和按弱点构造数据。[VenusOCR2.0](https://arxiv.org/abs/2611.32617)把表格表示压缩、并行草稿和外部多专家核验结合起来。对我们有用的是把预算用在少数高风险分歧上，并给同模型自证加入独立参照。上述报告各自的倍数不能横比。
- [PP-OCRv6 技术报告](https://arxiv.org/abs/2606.13108)继续发展专用轻量 OCR。这里实测的[冻结 medium 识别器](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec_safetensors)承担短行候选和对齐。在真实手写行上它能给出 VLM 词块以外的字，但直接覆盖会改错整行。小模型与 VLM 的协作是工程机会，研究重点落在谁有权改哪一处、此处证据是否可靠。
- 行业系统还能靠更好的训练、文档矫正、布局检测和服务优化提升。本研究只改冻结识别器的读法，适合归因到识别环节。若增益只出现在整页检测或文字归一化环节，要单独归功。

**优先做**　完整候选的局部证据检验、同一图像的救回与伤害配对、自然域的内容保持、按成本选择重读。贡献需要通过同候选、同预算的强基线检验。

**降为对照**　静态选头、全局减去无图分数、在同一滤波器上调方向或系数、无差别多视图投票、单独的 LaTeX 归一化和无约束生成后整体替换。它们仍可有效，单独作为主贡献很难解释收益发生的原因与边界。

**暂缓**　仅凭合成图上的高提升扩大结论、直接把大模型的自评分当真值、在候选尚未证明可靠时蒸馏或加 RL。优先弄清能救哪类真实错误、损坏哪些正确样本、需要几次额外前向。若简单方案在共同候选和代价下持平，保留简单方案。

## 5　投稿前的三项否决条件

1. 如果主结果来自标点宽度、无框表的序列化习惯或宏命令等价写法，只能报告格式适配。至少要有一个去掉这些项仍然成立的真实内容或结构结果。
2. 如果联合方法只赢贪心、输给同候选的纯似然或简单几何规则，最多得到机制结论。校验器需要在相近编辑覆盖下提高修正比例，或在相近收益下减少误改和时延。
3. 如果机制证据只在合成的重复模式上成立，不能主张自然错误也由同一通路造成。对真实收益样本和真实伤害样本都要做同位置干预，追踪原读、替代、局部和远端对照。无关区域引起同幅变化时应降级因果解释。

# 从 ICLR 2027 研究与评审讨论重看 OCR 忠实性

2026-12-24 · [文档索引](README.md) · [原始结果复核](records/2026-12-24-review.md) · [实验设计与数据集](TABLE_STRUCTURE_RESEARCH.md)

**建议先研究一个可以被数据推翻的机制，再决定训练目标。** 同一处视觉 token 可能同时包含局部字形或边界信息，以及从上下文整合来的规律。能否只减弱后者造成的错误影响，同时保留局部证据和模糊条件下的正确读法？这比「哪些头值得关掉」更能区分现有方法。当前证据仅支持提出这个问题。

## 1. 哪些研究方向在增长

用 [Paper Copilot 索引说明](https://github.com/papercopilot/paperlists)和 [ICLR 年度 JSON](https://huggingface.co/datasets/papercopilot/paperlists/tree/main/iclr) 做了同口径统计。主会记录按 OpenReview forum 去重，2026 年 19,814 条，2027 年 42,762 条。以下是标题或摘要命中率，同一篇可命中多组。含撤稿和桌拒，排除这两类后各行变化方向相同。词表反映术语能见度，会受命名习惯变化影响。

| 词组 | 2026 | 2027 | 排除撤稿和桌拒后，2026 → 2027 |
|---|---:|---:|---:|
| Agent / Agentic / Multi-agent | 2,434 (12.28%) | 8,369 (19.57%) | 12.43% → 19.77% |
| World model | 191 (0.96%) | 1,289 (3.01%) | 1.00% → 2.85% |
| Robot / Embodied | 809 (4.08%) | 2,446 (5.72%) | 4.21% → 5.21% |
| Counterfactual | 198 (1.00%) | 1,096 (2.56%) | 0.91% → 2.41% |
| Credit assignment | 92 (0.46%) | 521 (1.22%) | 0.46% → 1.25% |
| On-policy (self-)distillation | 1 (0.01%) | 812 (1.90%) | 0.00% → 2.03% |
| RLVR / Verifiable reward | 304 (1.53%) | 593 (1.39%) | 1.64% → 1.51% |
| GRPO / Group relative policy optimization | 484 (2.44%) | 1,201 (2.81%) | 2.45% → 2.88% |
| Diffusion | 2,144 (10.82%) | 3,562 (8.33%) | 11.05% → 8.25% |

**如何解读。** 代理决策、环境响应、选择性监督和反事实评价值得跟进。RLVR 与 GRPO 的命中率方向不同，无法据此断言强化学习退潮，更不能从命中率推断录用偏好。另一份[第三方录用索引 scime](https://atlas.scime.ai/venues/iclr-2027)也将 LLM agents、机器人行动与导航、视频生成、知识蒸馏列入增长较快的主题。其单标签分类和分母与上表不同。

**来源边界。** 2027 快照只有 Active、Withdraw、Desk Reject，不能拿 Active 充当录用。下文按论坛题名匹配论文，阅读公开版本的相关方法与实验章节，另标仅看摘要的工作。[AgenticDoc 作者](https://arxiv.org/abs/2612.34107)明确注明录用，第三方还收录了 [Retrieval](https://atlas.scime.ai/paper/182798/from-retrieval-to-recognition-how-vision-language-models-become-ocr-specialists)、[RIVET](https://atlas.scime.ai/paper/181674/visual-evidence-under-cross-examination-evaluating-and-controlling-decision) 和 [CARE](https://atlas.scime.ai/paper/189326/toward-counterfactual-learning-for-selective-re-examination-in-agentic-visual)。没有逐篇核实官方最终决定。下述评审意见来自公开讨论的镜像，包含作者后续回应，不代表会议统一规则。

## 2. 哪些论文改变了方案

| 研究与阅读重点 | 核心对照或发现 | 对本项目的具体影响 |
|---|---|---|
| [Do Robotic World Models Really Follow Actions?](https://arxiv.org/html/2608.24885v1)，§3–4 | WorldEcho 在偏离专家示范但可执行的动作上，同时检查画面完整性与运动是否跟随动作。WorldSync 单列动作覆盖、干预效应监督和动作模块。 | 在同一表格上只切换一条边界，检查结构是否跟着变化、其他位置是否保持。普通表格平均分很容易漏掉这种失败。 |
| [How Much Do Circuits Tell Us?](https://arxiv.org/html/2605.08348v1)，§4–5 | 六任务、七模型中，许多组件反复出现，但消融其他任务选出的组件也可能同样破坏当前任务。 | 用相同层、规模、激活强度及其他任务的头作对照。头重合、向右看或消融后降分，单独都不能确认特异功能。 |
| [From Retrieval to Recognition](https://arxiv.org/html/2609.21543v1)，§3、§5.4 | 固定接收方注意力，双向替换视觉源 Value。表格证据限于可见内容，排除结构标签和分隔线。 | 增加关系证据。即使只访问目标视觉位置，也要追踪该位置的信息来自本地还是远处。 |
| [Grounding on Request](https://arxiv.org/html/2610.33841v1)，§3、§5 | Flip / Stay 分别测相关证据变化和干扰变化。用同一批干预对做 paired SFT，分离多看训练样本和显式配对约束。 | 原计划的双向变化、稳定性与配对损失已有近邻。新增贡献必须落在如何隔离同一视觉位置内的两种影响。 |
| [Visual Evidence Under Cross-Examination](https://arxiv.org/html/2610.09550v1)，§3–6 | 在共享证据的干预矩阵中，RIVET 与无约束融合准确率为 83.33% 与 84.58%，证据重新绑定后效应转移指标却为 0.651 与 0.072。 | 改变一个单元格时，要测正确关系是否随动、效应是否泄漏到相邻位置。单一总分不够。 |
| [CARE / ReSee](https://arxiv.org/html/2611.00848v1)，§4–5 | 从同一决策状态比较继续观察或提交，消融中去掉配对决策对比使宏平均准确率下降 4.3 个百分点。 | 同一前缀、同一候选集、同一后续解码器做配对，分开记录感知失败、动作无效和选择错误。 |
| [Do We Really Need KL Divergence for On-Policy Distillation?](https://arxiv.org/html/2609.33791v1)，§4–5 | 用方向性二值信号替代完整反向 KL，检验高分歧 token 的作用。实验主要是数学与代码。 | 与简单符号监督、只看分歧的门控比较。一般推理结果不能直接当作 OCR 证据。 |
| [AgenticDoc](https://arxiv.org/html/2612.34107v1)，表 5 | 相同论文中四解析器平均分，Search-SFT 90.32，PPO 加 A2T-OPD 91.18。对比起点 SFT 87.46 与对比搜索监督得到的增量不同。 | 同一搜索轨迹给全部可比方法使用，单列额外前向次数、教师成本与推理开销。 |
| [ArmorOCR](https://arxiv.org/html/2608.20122v1) 与 [FineRich](https://arxiv.org/html/2612.11339v1) | 前者把特权变换视图的监督与后期奖励优化结合，后者从 HTML 生成细粒度标注，用局部视图指导整图预测。 | 特权局部图与可控合成已有先例。把局部增强和相同裁图蒸馏列为独立基线。 |

### 直接影响创新性判断的相邻工作

- 2027 索引中两篇撤稿的**摘要**已直接触及本项目。[复杂表格结构幻觉](https://openreview.net/forum?id=54SjvUzNub)以 PaddleOCR-VL-1.6 做跨度相关 SFT、DPO、GSPO。[GAD-RL](https://openreview.net/forum?id=mxZNlWMech)结合 OCR 忠实性任务奖励和动态门控蒸馏。只用于界定方法重叠，不引用其效果或猜测撤稿原因。
- [Vision-Default, Prior-Override](https://arxiv.org/abs/2606.28273) 已讨论晚层少量头与知识覆盖。[Causal Route Gating](https://proceedings.mlr.press/v306/cheng26d.html) 已按头分开视觉与文本来源。[SPC](https://arxiv.org/abs/2607.29240) 已研究有利先验和误伤。[CaL-VCD](https://arxiv.org/abs/2612.16828) 已按候选做局部遮挡与分数校准。[InVEST](https://arxiv.org/abs/2612.20913) 已有样本级视觉子空间干预。这些是跨会议近邻，不能把动态选头、局部遮挡或低秩投影本身当成新意。
- [地理先验研究](https://arxiv.org/abs/2612.36839)在固定像素下改变文字中的位置提示，并定位、干预受影响的表示。我们最值得检验的差别是**局部像素、文字前缀和直接注意力来源都可以相同，来源位置里承载的上下文信息却可能不同**。这个假设需在完整 OCR 输出上验证。

### 从三组公开评审和回复提取检查项

| 公开讨论 | 审稿人追问和作者补充 | 我们应提前做的实验 |
|---|---|---|
| [CARE](https://acceptodds.com/papers/iclr2027-2009) | 需要再看与再看能成功被混淆。回复给出本模型继续生成、参考答案不可见的复核。 | 单列可辨性、备选是否含正确答案、选中正确动作的概率。 |
| [AgenticDoc](https://acceptodds.com/papers/iclr2027-3739) | 搜索数据、训练状态和损失同时改变。回复补充相关方法和单步教师等对照。 | 给每个基线同等训练样本、搜索预算和候选，逐项替换监督方式。 |
| [TRACE](https://acceptodds.com/papers/iclr2027-55074) | 外部定位器的类别覆盖和迁移受到质疑。回复补充其他定位器和跨数据集评测。 | GT 框只报上界。预测定位失败计入总分，同时给出无外部定位器和同定位器的对照。 |

## 3. 现有五种解码方式还留下了多少空间

重新配对 [已有实验](records/2026-12-24-mitigation.md) 的 2,870 条生成记录。按模型、评测条件和图像分别对齐。下表以整句或整表完全正确计数。每版 287 张是多个条件的混合，包含开发数据、重复版式和 7 张已知手写案例，不含结构家族。此处仅用于决定下一步做什么。

| 模型 | 原模型正确 | 旧门控正确 | 错→对 | 对→错 | 两者都错但其他方法能读对 | 真值事后五选一上限 |
|---|---:|---:|---:|---:|---:|---:|
| Paddle 1.6 | 216 | 231 | 29 | 14 | 3 | 248 |
| Paddle 1.8 | 233 | 247 | 29 | 15 | 4 | 266 |

在**这五条完整输出**中，门控与上限的差距分别为 17 和 19 张，其中 14 和 15 张本可以保留原输出。另有 39 和 21 张五种方法全错，需要新的候选或视觉读取能力。上限使用真值，不能部署，也无法约束新的逐步组合策略。

### 清晰度这个简单替代解释有多强

补做一次离线重放。用灰度图内部像素的四邻域拉普拉斯方差做唯一特征。在 1.6 的 189 张 discovery + selection 合成图上，遍历相邻分数中点和两个端点之外，最大化整图正确数，同分取最小阈值。方差低于 41.8182 选原模型，否则选旧门控。阈值原样迁移到 1.8。手写样本单列，未参与本次比较。

| 合成图范围 | 原模型 | 旧门控 | 清晰度筛选后再门控 |
|---|---:|---:|---:|
| 1.6 全部 280 张 | 212 | 227 | 235 |
| 1.6 原留出 91 张 | 64 | 75 | 74 |
| 1.8 全部 280 张 | 227 | 242 | 253 |
| 1.8 原留出 91 张 | 73 | 84 | 86 |

**关键发现是数据设计存在捷径。** 120 张冲突图全通过阈值，40 张全局重模糊正常图全部被拦下。当前只有正常图接受全局模糊，冲突图采用局部模糊或小字。阈值能识别退化方式，无法说明它学会了判断局部证据。91 张留出来自 13 个家族，已经被多次查看。两版的变化方向不同，不能据此推荐上线。这里只在缓存结果间选择，没有新推理或计时。

## 4. 优先检验的机制

**问题。** 在冻结的生成式 OCR 中，模型可能正确定位了字符或边界，却从该处读到了受远处规律影响的特征。现有 L13 掩码结果只定位了直接访问的来源。屏蔽某个头的已生成前缀，不能抹掉早先写入视觉位置的信息，也不能排除当前查询向量对上下文的依赖。

### 第一步，制造一个能区分竞争解释的测试

保留[384 张首轮设计](TABLE_STRUCTURE_RESEARCH.md)，即 48 个版式家族 × 局部真值 A/B × 远端规律 A/B × 清晰/弱线。四种结构组合都用相同的质量档。在下一轮对所有组合再对称加入全图与局部退化。表格优先做跨格和独立空格互换，正文用固定字框内的字形与远处语境互换。额外构造同一页有两个局部例外且其中一个与模板相符的样本，防止全局质量规则同时支配两处判断。

- 远处规律先只放在目标之后，保持诊断用 token 前缀完全相同。核验处理器输出坐标、局部像素与合并网格，避免自动缩放改变局部。自由生成另报前缀不一致和无法对齐率。
- 同一局部真值下变换上下文，比较模型是否被诱导出特定错误。同一上下文下切换局部真值，要求两张都读对。再交换第二个位置的边界，检查首个位置与无关内容是否保持。自然无框歧义单列。
- 不把第一枚 BPE 的分数当整词。文字比较从共同前缀到共同后缀的候选分支，另做分词数匹配。表格在规范网格比较锚点、跨度与空格，按物理位置区分正确改动、相邻位置的误改和序列错位。

### 第二步，定位上下文影响经过哪里

记输入为 I(x,c,q)，x 是局部事实，c 是远端规律，q 是质量。固定 x、q，从相反规律的配对图取供体。在视觉编码器、projector、解码器图像位置分别做替换。各阶段单独测，不把非线性效应相加为百分比。

| 操作 | 若输出向供体规律移动，意味着什么 |
|---|---|
| 固定接收方注意力，仅交换**目标位置**的 Value | 即使局部像素相同，这条局部传输路径也携带了上下文相关信息。 |
| 只交换远端位置的 Value | 模型可以直接从远端图像读取规律。 |
| 固定接收方 Value，仅换查询或注意力分布 | 上下文可能主要改变检索位置或权重。 |
| 固定图像，交换之前的合法生成前缀 | 在额外的前置模板条件下估计历史影响。与后置模板实验分开。 |
| 固定 c，仅交换 x | 测同一组件是否还传递真实局部差异，防止通过破坏读图能力消除上下文影响。 |

每种操作双向执行。自我替换、等面积错位、同层同强度随机头、图像其他位置和其他任务头均为对照。预先在发现集确定层与证据区域，在独立家族上汇总。对同一组头若只能观察到注意力偏移，或对照头也产生同样效应，就不主张特定通路成立。

定义固定方向的候选分数 s = log P(A) − log P(B)。分别报告切换 x 时的有向响应、切换 c 时的有向响应与绝对变化，以及对无关格的影响。先看输出再看内部干预，按源文档或版式家族做配对区间。**支持该假设需要同时满足**局部清晰、远端规律能系统地双向改变读法、只换目标位置的内部信息能转移该效应、削弱这条影响后局部切换能力仍在。若效果主要通过查询、前缀或直接远端读取发生，则改做对应机制。若只有弱线有效，只讨论不确定性下的上下文利用。

## 5. 从同一个因果实验得到两种候选方法

下面是待验证的设计。前一版的全头抑制和动作分类器保留作基线。先确认存在可分离的作用，再确定是否值得训练。

### 免训练，利用相同局部的不同上下文进行替换

1. 从冻结模型预测的版式和局部定位中找候选事件。保留原图、目标及缓冲带。对有明确网格的表格，在目标之后构造两个平衡的参照视图，一个让远处同列分隔更常出现，一个让它更少出现。只改远端线段，保持文字与分辨率。参照不能依赖目标真值，无法可靠编辑时回退。正文先在可控渲染中验证，真实文本的自然语境替换尚待解决。
2. 在验证过的层，取两个参照视图的局部 Value 平均值作为模板平衡的候选特征。只在目标步对接收方对应位置做插值，保留原查询、注意力和其他位置。平均是可检验的近似，非线性交互可能使它无效。单独比较原图、两个视图直接平均分数、多数投票、同预算裁图复读与随机供体。
3. 仅当局部证据可判读、参照操纵有稳定影响、编辑后候选得到局部支持且未损坏邻格时接受，其他情况保留原输出。用相同验证器分别搭配有无内部替换，避免收益全部来自后验验证器。

### 有训练，把配对干预的效果学成单图操作

冻结 OCR 权重。训练时给小型残差模块同一位置的多个上下文版本和局部反例，推理仅给原图的隐藏状态、预测位置和质量信息。将离线双视图产生的局部修正作为教师候选，**只在可辨且修正有效的样本上学习它**。若离线上限不够，优先改造候选。

- **保留相关差异。** 仅改变真实边界或字形时，约束两个分支的分数向各自正确方向变化，并考查完整生成。
- **减少无关差异。** 同一清晰局部只改远端规律时，压低目标输出的无关变化。保持远端本身应有的正确改动。弱证据时允许必要上下文参与，避免无条件不变性。
- **保护其他决策。** 对原本正确、无关位置以及模糊但上下文有益的样本设置保持损失。以相同误伤率或额外延迟比较救回率。分别评估单图模块能否重现配对干预后的行为，以及它是否仍保留对真实边界变化的响应。

### 如何排除「只是多训了一轮」的解释

所有训练臂使用相同冻结主干、预测定位器、外接参数规模与图像家族。记录标签来源、离线供体及教师调用、训练算力和测试时前向次数，额外数据或计算的版本单列。

| 待排除解释 | 必须能区分的对照 |
|---|---|
| 数据增广本身就有效 | 普通监督、同四联图独立监督、打乱配对、正确配对。保持图数和更新数相同。 |
| 用最终分数就够了 | 同外接动作空间的完整动作枚举与终局奖励学习，另比较只看最终正确性的策略梯度基线。离散动作很少时优先精确枚举。 |
| 只是更复杂的分类器 | 清晰度阈值、分数差门控、等参数非机制模块、原 Top-10、仅按视觉/文本来源分路。 |
| 多看两次就能解决 | 相同视图直接投票、局部放大、对比解码、相同验证器但无内部替换。 |
| 只是把所有上下文都压低 | 易读冲突、易读正常、退化冲突、退化正常对称评估，同时检查真实局部变化响应与非目标误改。 |
| 记住特定词、头编号或模板 | 文档、模板、词族隔离，跨模型重定位与原编号迁移分开。训练只见横向，测试纵向，再用独立真实表与文字检验。 |

**进入下一阶段的条件。** 若比较发现平衡视图直接投票即可达到相同收益，采用更简单的基线并把贡献限定为机制发现。若错位供体和目标供体无可区分的差异，停止这条激活替换路线。若正确配对与打乱配对表现相当，不主张反事实监督带来了增益。若仅合成有效，明确报告真实场景未验证。当前不启动大规模 RLVR 或外接模块训练。

## 附录，统计复核

<details>
<summary>两年索引的选择规则与文件指纹</summary>

取 `track == "main"`，两年主会记录的 `openreview_forum` 均唯一。标题与摘要之间加空格、转小写，连续的非英文字母和非数字替换成一个空格。各行独立做一次全词匹配，模式两侧加单词边界。保留集额外排除 `Withdraw` 和 `Desk Reject`，分母分别为 13,696 和 33,136。以下模式与主题表同序。

```text
agents?|agentic|multi agents?|multiagents?
world models?
robot|robots|robotic|robotics|embodied
counterfactuals?
credit assignment
on policy (?:self )?distillation
rlvr|verifiable rewards?
grpo|group relative policy optimization
diffusion
```

下载文件为 [iclr2026.json](https://huggingface.co/datasets/papercopilot/paperlists/resolve/main/iclr/iclr2026.json) 和 [iclr2027.json](https://huggingface.co/datasets/papercopilot/paperlists/resolve/main/iclr/iclr2027.json)。上游会更新，复核前比较 SHA-256。

```text
92018ba2d5ed6996261c08ed5577bfafb5b95512cf8b88583bec1941afae0282  iclr2026.json
1e4bba7ea82cda92c1e3306a556a0dbf2887d2a79da197204bfca9d19b7ec859  iclr2027.json
```

</details>

<details>
<summary>用已有运行目录重算第 3 节，按 1.6、1.8 的顺序输出</summary>

在仓库根目录使用带有 NumPy 和 Pillow 的 Python 环境执行。每版第一行依次输出原模型、门控、救回、误伤、遗漏可救回、五选一上限。接下来依次输出合成全集和原留出集的三种策略结果。

```python
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

root = Path("runs/mitigation_eval")
data = Path("runs/cross_task_pilot")
images = {r["sample_id"]: data / r["image"]
          for r in json.loads((data / "manifest.json").read_text())}


def sharpness(sample_id):
    key, _, radius = sample_id.partition("_blur")
    path = (root / "blurred_normals" / f"{key}_b{radius}.png"
            if radius else images[sample_id])
    with Image.open(path) as source:
        x = np.asarray(source.convert("L"), dtype=float)
    return np.var(x[2:, 1:-1] + x[:-2, 1:-1] + x[1:-1, 2:]
                  + x[1:-1, :-2] - 4 * x[1:-1, 1:-1])


base, gate = "baseline", "gated_top10_zero"
for model in ["paddle16", "paddle18_zeroshot_v16heads"]:
    outputs = defaultdict(dict)
    with (root / f"{model}_mitigation.csv").open() as stream:
        for r in csv.DictReader(stream):
            key = r["split"], r["eval_slice"], r["sample_id"]
            outputs[key][r["method"]] = int(r["exact"] == "True")
    assert len(outputs) == 287 and all(len(d) == 5 for d in outputs.values())
    print(model, np.sum([[d[base], d[gate], d[gate] > d[base], d[gate] < d[base],
                          max(d.values()) > max(d[base], d[gate]), max(d.values())]
                         for d in outputs.values()], axis=0))
    synth = [(s, sharpness(i), d) for (s, k, i), d in outputs.items()
             if k != "viscgec_hand"]
    if model == "paddle16":
        dev = [(v, d) for s, v, d in synth if s != "heldout"]
        scores = sorted({v for v, _ in dev})
        cuts = [0] + [(a + b) / 2 for a, b in zip(scores, scores[1:])] + [scores[-1] + 1]
        threshold = max(cuts, key=lambda t: sum(d[gate if v >= t else base] for v, d in dev))
        print(threshold)
    for held_only in [False, True]:
        print(np.sum([[d[base], d[gate], d[gate if v >= threshold else base]]
                      for s, v, d in synth if not held_only or s == "heldout"], axis=0))
```

</details>

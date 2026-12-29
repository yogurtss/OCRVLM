# 冻结 Paddle 的局部复核实验

[算法选择和结果](records/2026-12-26-frozen-ocr.md) · [按数据集计分与复跑](records/2026-12-26-dataset-metrics.md) · [ICLR 2027 评审与相关工作](ICLR27_OCR_METHOD_REVIEW.md) · [方法配置](../configs/server.yaml) · [可选数据配置](../configs/datasets/public_eval.yaml)

本地开发只需要少量真实图、一次可重用的原始解码和成本明确的校验。服务器才承担规模验证。所有选择都先与原读比较，任何阶段放弃改动均输出原读，照常计分。当前输入为裁好的文字、表格或公式图，已知任务类型。只使用图像、原始转录、冻结参数和生成上限。真值、目标词、样本来源、切分和难度标签均不参与决策。

## 一　决策单元

本地先跑 `cover_lines` 与 `span_fusion`。两者重用原生单流贪心的输出与截断状态，基于相同两条转录比较不同的打分位置。需要单处对照时再加 `boundary_sum`。只在以下情形允许改动。实现入口为 [selective_read](../src/ocr_mech/interventions/selective.py)。短行的主算法见本节 1.5。各分支是否有效分开验证。

| 对象 | 可提议的变更 | 如何验证 | 什么必须保留 |
|---|---|---|---|
| 手写或印刷短行 | 最多三个分歧片段，允许替换、插删与换位 | 冻结 VLM 的可见前缀概率与 CTC 全路径分联合打分 | 共同字符和仅含符号差异的独立片段 |
| 短行单处对照 | 替换一处字母、数字、汉字或相邻换位 | 冻结 PP-OCRv6 与 VLM 的局部序列优势，另测同一字的图像位置干预 | 其他字符及标点，不做插删 |
| 表格第一行 | 将框外题注与表体分开 | 第一道实线两侧独立 OCR，外侧匹配且内侧不能同样解释 | 原始题注和全部表体，输出中另存 `caption` 和 `outside_row` |
| 有完整边框的表格 | 由单元格边界恢复跨行跨列标记 | 所有局部分隔线可确定，全部单元格能拼成不交叠矩形 | 每个内容锚点的格位和文本 |
| 公式右侧编号 | 补回单个分离的编号 | 两种尺度独立识别结果相同，位置、尺寸和编号语法成立 | 公式主体和界定符 |
| 重复上下标 | 调整数字依附于字母还是与字母同级 | 用两套字形重渲染，分别与原图比较 | 原子、顺序、运算符和其余作用域 |

短行使用另一台已经训练好的冻结识别器，属于免训练推理，有外部权重和额外成本。`regional` 的表格和公式分支仅使用原有 Paddle 及确定性图像运算。`regional_ctc` 在题注核验也使用 PP-OCRv6。`guarded` 完全不加载 PP-OCRv6。多行正文、高度不规则的表、无定位依据的公式通常保持原读。模型达到 token 上限、输出为空、改动不能无损回编码或超过预算时同样保持原读。把放弃计入分母，统计达到上限的次数。

### 1　单处对照与原文保真机制

[行级提议、重打分和复核](../src/ocr_mech/interventions/line_evidence.py) · [CTC 路径求和](../src/ocr_mech/adapters/ctc.py) · [位置干预](../src/ocr_mech/experiments/line_probe.py)

1. 用可见长度和图像宽高比筛选可能的单行。原读长 8–72、无空白或替换字符、估计字符宽度 6–48，图像宽高比至少 5，宽高比除以估计宽度为 0.42–1.5。记原读为 $y$，辅助读为 $r$。对齐最小编辑路径，同成本时偏好更少的插删。一次候选仅交换一对相邻字符或替换一个字符。$y'$ 把候选写入原读，$r^-$ 把这处改回原读，其余位置不变。
2. 令 $C(s)$ 为原图下所有折叠到 $s$ 的合法 CTC 路径概率之和的自然对数。保留 blank 和原字母表概率，不对截取的列重新归一化。无法编码、无可行路径或非有限分值均放弃。取 $c=\min\{C(y')-C(y), C(r)-C(r^-)\}$，只送前 3 项进入 VLM。
3. 原串与替代串用同一 BPE 规则编码。对齐最长公共前缀及不重叠的公共后缀，分歧部分完整计分，向右再看相同的最多 6 个 token。遇到串尾就计 EOS。令 $b=\ell(y')-\ell(y)$，其中 $\ell$ 是该段在原图下的条件对数似然之和。先按 $b+\min(5,c)>0.5$ 选出唯一赢家。`line_evidence` 到此为止。
4. `local_evidence` 对赢家做额外检查。由 CTC 贪心非空白帧段中点，扣除补白后估算位置。对包含 $n$ 个变化字符的窗口取宽约 $(1.4+n)W/|r|$，上限 $0.4W$。在目标和不相交的远端分别施加标准差约 $0.17H$ 的高斯模糊。$g_v=C_v(y')-C_v(y)$。要求

$$u=\min(g_{\rm 原图},g_{\rm 远端})-g_{\rm 目标}>0,\qquad b+\min(5,c,u)>0.5.$$

失败即停止，避免用下一个候选反复尝试。分数是一个需要验证的决策规则。CTC 与 VLM 都带上下文，不能把二者视作独立概率源。复核窗口往往覆盖邻字，位置效应只能表明相对敏感性。离线再用相同面积且墨量尽量接近的错位窗口检查结论，并分别测两台读者。保留 `line_evidence`、单独提阈值、同改动数排序和只做近端模糊的对照。

**单处强对照。** `boundary_sum` 在第 3 步直接用 $b+c>0.5$，无额外截断和位置否决。第 1 步的提议、每个候选的 CTC 分和 VLM 短串分都与 `line_evidence` 逐一核对。第 3 步还在同一批 logits 上存下只计首步 `stop_first`、恰好计完双方所有分歧 token 的 `stop_boundary`、再加一个相同 token 或 EOS 的 `stop_one_more`。三项离线消融的决策都保留 $c$ 和同一阈值。未标准化不同数量 token 的似然，因而原生路径长度仍可能影响分数。

### 1.1　检验原文为什么会输给常见写法

[等价切分](../src/ocr_mech/interventions/anchored.py) · [目标路径](../src/ocr_mech/experiments/anomaly_probe.py) · [逐边对照](../src/ocr_mech/tracing/query_edges.py) · [位置计分](../src/ocr_mech/metrics/faithful.py)

**先以自由输出定层，再用强制前缀检验机制。** 每次只把人工抄录 $s$ 的一个错字或换位改为人工修订 $a$，其他位置都保留。将目标位置分别从两种字符串投影到原始输出。所有最优编辑对齐给出同一个等长区间，而且两种投影一致时才判为原文、修订或其他。否则明确列作歧义。后两步会使用标注，只能做测量。

1. 记 $g=\ell(s)-\ell(a)$，正值支持抄录。这与早期记录中常见词减原文的 $M$ 反号。原生分词下对齐两条路径，分别计算首个不同 token 和完整分歧加公共右锚的条件对数概率差。分数和候选均固定顺序。复核候选时把 $s$ 换成辅助识别器的提议，$a$ 换成原读。
2. 对相同的两串字，只把分歧覆盖的原生 token 各自解码后逐 Unicode 字符重新编码。要求解码到完全相同的原字符串，原生公共前缀和右锚 ID 均不改动。重新确定第一个不同 ID。报告新旧查询位置是否一致、两条路径的长度是否相同。逐字产生的 ID 串未必是训练时规范的 BPE，分数变化可能还包含训练分布偏移。不能解释为模型已经会自由生成另一串字。
3. 在首个分歧的查询处，分别阻断 L13 的 H0/4/5/10 或 L12 的 H4/12/13 到目标图像列、等量远端图像列、已生成前缀（含当前作为输入的 token）的注意力边。提示保留。对 L13 其余 12 个头分成三份，各四个头，重复目标操作后取均值。用梯度关闭的原生前向执行干预。在两条路径上使用相同的行和列。只处理该查询的直接边，不能据此排除早层或邻位传递的历史。
4. 另在图像空间比较原图、目标和错位模糊。优先用 CTC 对齐，失败时按字宽近似。错位区等面积、尽量等墨量且与目标不交。记录实际覆盖和重叠。$g_{\rm far}-g_{\rm near}$ 衡量目标清晰度的相对作用，阻断注意力时报告 $g_{\rm cut,target}-g_{\rm cut,far}$。这两个符号约定的物理意义不同。
5. 对同一文本对，分别合成真的写了 $s$、真的写了 $a$ 的两张图，其余像素逐点相等。两张图再各模糊目标一次，另做目标留白。定义 $P=(g(x_s)+g(x_a))/2$ 和 $D=(g(x_s)-g(x_a))/2$。对称条件下，前者度量整体偏移，后者度量分数随局部字形变化的幅度。可将任一分数写成 $P\pm D$。若切分主要改变 $P$，就应同时观察到非常见字收益和常见字损失。推理时拿不到另一张反事实真图，不能把 $P,D$ 当成推理特征。

### 1.2　让切分只影响有局部支持的竞争

`regional_units` 保留 `regional` 的两个非短行分支。在短行分支中使用同样的至多三个候选。改用未截断的 $b+c$ 选定一个候选。若 $c\le 0$ 或 $b+2c\le 0.5$，直接保持原读。余下情形才运行目标和错位 CTC，记

$$v=\min\{c,\ \min(g_{\rm 原图},g_{\rm 远端})-g_{\rm 目标}\},\qquad S=b+v.$$

- 要求 $v>0$。若 $S>0.5$ 直接接受。若 $S+v\le0.5$ 无法翻转，直接拒绝。
- 只有 $S\le 0.5 < S+v$、提议的原生 ID 更多、逐字后两边 ID 总数一致且解码无损时，才使用同一图像嵌入，重算逐字首步及完整路径差 $z_1,z_*$。额外支持量为 $B=\min(v,\max(0,\min(z_1,z_*)))$。其余情形 $B=0$。接受条件为 $S+B>0.5$。
- `unit_no_split` 将 $B$ 固定为零。`unit_length` 在全部相同的合格位置取 $B=v$，只看长度条件，省下 VLM 复核。`ctc_unbounded` 直接按 $b+c$ 判断。`regional` 还有截断与选择顺序的区别，不能仅凭两个方法的差推断逐字分数有用。各项同候选消融见 `score_lines.py`。阈值、上限及加法是推理启发式，并非后验校准。


### 1.3　仅用 Paddle 检验相邻字是否替当前字作了决定

[右邻复核](../src/ocr_mech/interventions/right_context.py) · [自然图测量](../scripts/probe_handwriting_neighbor.py) · [成对图像与计分](../src/ocr_mech/experiments/merge_probe.py)

**机制实验。** 限单字分歧及左右相同的汉字。用原生 token 的字符偏移和无损解码分为修订与右字合词、两边单字、原文与右字合词、两个左侧合词方向。用 CTC 峰估计三字位置，要求邻字读法正确且两条路径投影唯一。用三个等宽、不交叠的区域分别模糊。每次保持图像大小、目标前缀、两串读法和分词不变。定义

$$d=(\ell_{\rm 原文}-\ell_{\rm 修订})_{\rm 模糊右字}-(\ell_{\rm 原文}-\ell_{\rm 修订})_{\rm 模糊左字}.$$

预测修订合右字时首步 $d>0$，原文合右字时 $d<0$。在相同字符串的逐字路径、原生完整短串上分别重复。另要求真实生成过的前缀 ID 和首个分歧 ID 与被测路径一致再统计。真实相邻字和逐字合成图的定位不同，分母与区间分别报告。该实验用了人工原文与修订，以下推理过程用不到二者。

**推理。** `right_context` 对未截断的短行，直接用贪心时的原生 ID 作前缀。仅考虑非行首、由两个及以上汉字组成的 token 的第一个字。令 $T(a)$ 是单独解码后以 $a$ 开头的所有 token。对词表中有独立编码的汉字 $a$ 计算

$$q_i(a\mid x)=\sum_{t\in T(a)}p(t\mid x,y_{<i}).$$

保留词表全部概率作为分母，包括 EOS 和非汉字。只投影一步，未求和跨多步的全部可能切分。去掉原字后只看第一名。原图 $q_i\ge0.01$，不得与后一个字相同，替换后能无损编码且未触及上限。按竞争字原图概率最多选 4 处。

用字符宽度模板和竖直墨量谷值做动态规划切分。对每个位置保持前缀 ID 不变，取四张同尺寸图。第一张仅模糊右邻字，第二张只将当前字右边界以后的像素涂白，第三张模糊当前字，第四张在当前字左边模糊与右邻窗等宽的区域。模糊标准差为 $0.17H$。窗口放不下就跳过。竞争字须在前两张各自取得绝对概率大于 0.5，同时在后两张各自输给原字。前两张概率最小值最高者可替换一字。触发上限为一次原图重放和 16 张变体，每批至多 8 张。`regional_right` 仅在 `regional` 保留原读后才尝试本规则。两者的表格与公式分支与 `regional` 一致。

`score_lines.py` 从同一竞争池重放 `flank_right`、`flank_end`、`flank_no_control`、`flank_target`、`flank_displaced`、`flank_wrong`。依次为右模糊单独通过、留白单独通过、两视图通过、仅保留目标否决、仅保留左侧否决、只让两个对照视图决定。原读和新读都可能在干预中失去上下文，因此必须同时报改对与改错。

### 1.4　完整原生路径对照与共同候选

[`span_fusion`](../src/ocr_mech/interventions/span_fusion.py)沿用单处方案的短行筛选。两个输出的第一个不同 ID 可能早于实际争议字，也可能在一侧已经包含右邻字。把两条文字的共同部分固定，比较完整的原生编码。这样无需在推理时估算手写字框。

1. 以主模型的原读、CTC 辅助读构造编辑距离前后缀表。所有最优路径都将相同字符匹配到同一个位置时，该字符才是锚点。两个锚点之间保留完整分歧，含空串。超过三处时先合并相隔最近的两处。最多 8 条不同候选。过长、不可逆编码、缺 CTC 路径、出现重复候选或分数非有限时退回原读。
2. 对每种组合 $z$ 的整行 $s_z$，令 $F(z)=C(s_z)+\log p_{\rm VLM}(\mathrm{enc}(s_z),\mathrm{EOS}\mid x)$。所有路径在原图上一次批量计分。用两台读者原来的词表和等权重，无额外训练、长度除法和逐字重编码。
3. 固定其他位置，令 $d_i(z)=F(z_{i\leftarrow1})-F(z_{i\leftarrow0})$。仅当保留字母数字和汉字后内容不同且 $\min_{z_{-i}}d_i(z)>\log4$ 时才采纳第 $i$ 处。符号和文字位于同一分歧内时可以一起改变。独立符号不改。若采纳 $k>0$ 处，逐处相加可知总分提升大于 $k\log4$。这个性质不保证转录正确。
4. 从同一份候选缓存离线复算 `span_first`、`span_whole`、`span_map_content`、`span_original`、`span_unprotected`。依次检验只用 VLM 的首个分歧项、同门槛整行二选一、保护独立符号并按改动数罚分取最大值、只在原读上下文验证、去掉符号保护。比较整行时另列按同改动数排序的结果。该排序使用整组的覆盖数，只作离线对照。

**机制验证**　[停止位置与局部干预](../src/ocr_mech/experiments/span_probe.py)重放每个分歧，核对首步与完整分数一致。将双方前缀解码到首个不同 ID 为止，按是否进入、是否覆盖完分歧，以及覆盖的共同后文是否等长归类。未完成的字节另列。自动右邻实验中取提议减原读，人工实验中取原文减修订。近端和远端的实验在固定候选上移动等宽模糊窗口，真值只在事后给分差定向。对称替换字形的合成实验另报首步到完整分的同图变化。

**混排文档**　`span_lines` 在短行入口加一道[横向投影检查](../src/ocr_mech/interventions/partition.py)。局部深色笔画必须只形成一条明显的水平文字带。其余情况保留原读。该条件来自一次真实双行误删，属于事后修正。它不识别目标词，不会改变表格、公式分支。服务器应同时运行 `span_fusion` 和 `span_lines`，把两者输出有差异的原图都留作复核。

**同读者对照**　[`view_fusion`](../src/ocr_mech/interventions/view_fusion.py)把另一读者换成同一 Paddle 对另一种采样的贪心读法。尺度目标 1.55，改变补边，保持处理器的像素上下限。超过 1,024 token 跳过。要求表格 OTSL 网格一致、公式的命令与界定符序列一致。每格文本和每个 TeX 命令保持为整单元。用两幅图上相同模型的原生路径分数之和替代 $F$，保留组合、门槛与内容保护。注意两幅图得分相关，不代表两个独立观测。`rescaled_only` 直接使用非空且未截断的第二次转录，`views_whole` 在两条完整转录之间选择。单独显式运行这一项，避免每次本地迭代都付出两遍生成的代价。

### 1.5　主算法，比较同一可见前缀的概率

[`cover_lines`](../src/ocr_mech/interventions/cover_fusion.py)以 `span_lines` 的可打分候选为起点。对固定上下文里每一对只差一个片段的字符串，取共同原生 token 前缀 $h$，分别要求写到分歧末尾再加一个右邻共同字符。最短也要覆盖实际第一个不同的字符。到行尾要求 EOS。[前缀枚举](../src/ocr_mech/interventions/prefix_mass.py)汇总第一次写出该前缀的所有允许路径。末 token 可越过终点，不裁断词。此前的历史固定。不枚举需拼接多个不完整字节片段的字符，使用完整词表归一化。每侧 16 个待展开历史，包含空历史。超预算或缺少任一规范路径时，整对回退到 1.4 的完整路径差。

把上式的 VLM 项换成相应前缀概率的对数差，保留完整 CTC 路径分差。每个上下文都要超过 $\log4$，保留独立符号与单行检查。同一位置在不同上下文中会有不同的前缀，不能沿用 1.4 的全局单调保证。`score_lines.py` 从同次前向读出 `cover_native`，只取到同一终点的规范路径。`audit_cover_lines.py` 另用相同修改数的首步和整行对照，分别报告失去的原全对行与来源组。

`document_fusion` 在 `cover_lines` 未修改且原读非空、未截断时，允许表格、公式以及长度至少 8 且不适用单行入口的文字进入上节的 `view_fusion`。单行规则明确否决的文字不再尝试。两个分支都从贪心读法开始，不串改。表格和公式没有使用 CTC。该分支耗时较高，建议与 `view_fusion` 成对比较。`--frame-check` 只在评分侧另报一个事后对照，沿标题下方横线的斜率检查争议区的上边框，支持度大于 0.5 时撤销题注分离，恢复原读。

### 2　表格边界与内容

[题注](../src/ocr_mech/interventions/table_caption.py) · [网格](../src/ocr_mech/interventions/rulings.py)

- 首行须为一个铺满全宽的标题，正文至少还有两行且可单独组成合法表。根据平均行高，在顶部沿小斜率寻找第一条相对上下两侧都较暗的连续分隔线。过于贴边、线下空间不足或距离过远就停止。分别读取线上和线下区域。相似度为大小写折叠后仅保留字母、数字、汉字的 $1-d/\max(|a|,|b|,1)$。仅当外侧得分至少 $2/3$ 且领先内侧至少 $1/3$ 才分离题注。图像在表格内外都有相同标题时必须保留。表体按区域评估，整页使用时须把题注放回阅读顺序。核验可逆性用 `outside_row + pred == baseline.pred`。
- 未分离题注的表允许验证网格。当行列数与外边框、内部线段均可配准时，逐段测存在性。线段有效部分的最大覆盖率高于 0.84 视为存在，低于 0.16 视为缺失。任何不确定、交叉归属、非矩形或会吞掉内容的提议都中止。无框表中“第一个格有内容，后面都是空格”可能代表小标题或缺数据。这个区别仅凭文字常常不可辨认。
- `format_only` 不看图。它将汉字间的英文逗号替换为全角逗号，同时将多次出现、后接稠密数据行的空尾标题行改成整行跨列。`regional_style` 在区域校验后再做此操作。两项单报，检验基准格式偏好。另比较所有单标题直接分离、只判断边界、只读外侧和反向读内侧。

### 3　编号与数学关系

[编号](../src/ocr_mech/interventions/equation_tag.py) · [关系候选](../src/ocr_mech/interventions/anchored.py) · [图像证据](../src/ocr_mech/interventions/formula_image.py)

在末端空白中寻找独立的小块。只能接受有明确括号或编号语法、两次 OCR 得到同一值、原式没有编号且能安全插入的情形。另看无编号和已有编号样本上的误插、误改与失败率。

对类似 `a_{b2}` 和 `a_{b_{2}}` 的歧义，候选只修改一处依附关系，要求前面存在同类型的重复模式。最多 6 项。Matplotlib MathText 分别用 cm 与 stix 渲染有限语法子集，不执行 TeX，不支持的宏直接跳过。按水平累计墨量分位数对齐，保留垂直位置，用单位化墨迹向量 $I,R_0,R_1$ 比较

$$e=\frac{I^\top R_1-I^\top R_0}{\max(10^{-5},1-R_0^\top R_1)}.$$

两套字体都要求新匹配度至少 0.55、$e>0.25$，按较小的 $e$ 排序。原子不变的约束用于防止把枚举逗号变成小数点。真实公式仍需另用保守 token、去编号后的主体、签名树以及服务器 CDM 等独立评价。

## 二　如何把机制假设转成可否决的算法

[四条件重放](../src/ocr_mech/interventions/factorial.py) · [变长候选](../src/ocr_mech/interventions/anchored.py) · [分辨率对照](../src/ocr_mech/interventions/view_replay.py)

对固定候选及匹配的右锚点，记录替代路径相对原路径的对数似然差。$b$ 为完整条件，$h$ 为后约三分之一层屏蔽距离至少 4 的已生成 token，$d$ 为平滑合并后的二维视觉特征，$h_d$ 同时实施两种干预。保留提示、视觉位置和输出位置。已写入早层及最近 token 的信息依然存在。不要把 $h$ 称作纯视觉读法，也不要把 $d$ 称作纯语言先验。

- `factorial` 用原读每步概率不低于 0.005 的两个替代 token 提议，最多复核 6 处。对替换、插入和有限删除，要求 $h-b$ 和 $h-h_d$ 同时为正，再要求 $b+\min(5,h-b,h-h_d)>0.5$。
- `anchored` 加入完整字符串、跨格与上下标候选，按 $\min(h,h-h_d,b+5)>0.5$ 选择。两种方法都使用公共前缀缓存与树形注意力，一次批量重放原路径，再批量重放候选短后缀。每条分支只看到分叉前的原前缀和自身祖先。
- 固定候选，分别计算似然、只去历史、只用视觉差、相加、差分中的差分、联合门控及使用标签挑最优候选的上界。上界只作候选召回诊断。相加或只去历史能解释收益时，不能宣称两条路径必须交互。
- 合成换位、跨格和上下标只检验方向、覆盖和不变量。先看自由生成，再看强制前缀的分数。在真实图上检验同一操作带来的救回与误改。若只在合成规则线或重复公式上成立，应将该分支标为机制实验。

### 只用 Paddle 验证同一处证据

[注意力与分支实现](../src/ocr_mech/interventions/focus_replay.py) · [逐分支等价性与清理测试](../tests/unit/test_focus_replay.py)

`focus` 检验一个具体推论。若两条路径的差异来自目标字形，改变该处像素应当比改变错位像素更能拉开两者。若分歧只出现在第一个 BPE 而对齐后的短串不同意，拒绝覆盖整段原读。此方法在 HME 的事前固定检查中失败。保留实现用于复现实验，默认关闭。

1. 将原读无损编码。重放一次，取概率不低于 0.05 的最强异读，按概率选至多四个分叉点。复用同一份前缀缓存，分支互相不可见，贪心推进最多 10 个 token。只允许在至少三个连续公共 token 或共同的 EOS 处接回原读。接回后重新编码，要求首次分歧位置不动。正文与表体只允许一个字或一次相邻换位，表的 OTSL 标记不变。公式允许一个符号及相邻作用域边界，或显式单字符上下标，禁止变更宏序列。
2. 取分叉处查询，用模型实际的多模态位置编码和分组查询注意力重建第 12 层第 4、12、13 头的注意力。三头沿用早期视觉路径探针，以零为起点。在合并后的二维图像网格上对各头取平均，分别对横、纵边际取众数。这是定位假设，边际众数可能不对应同一实体。前向钩子在 `finally` 中清理。
3. 最多复核两个合格候选。固定图像网格，构造原图、目标模糊、错位模糊、双轴放大、镜像位置双轴放大、仅水平放大与镜像位置水平放大。模糊区域约 4.5 个合并网格宽高，宽不超过图宽 32%。放大采用 $1+\exp(-(x-t)^2/(2\sigma^2))$ 的逆累积分布重采样，$\sigma$ 是轴长的 16% 与 1.55 个网格间距中的较小者。镜像位置靠近中心时会重叠。每个视图的视觉 token 相等，七个视图总计算量仍需全部计入。
4. 对第一步和含完整分歧及右侧最多 6 个公共 token 的路径，各记七个图像条件下的替代减原读分数为 $(b,o,d,m,m',h,h')$。令 $S=b+\min(5,\min(b,d)-o)$。两个放大方向均优于相应镜像时令 $Z=\min(m,h)$，否则 $Z=-\infty$。选择

$$\max\bigl(\min(S_{\mathrm{first}},S_{\mathrm{span}}),\min(Z_{\mathrm{first}},Z_{\mathrm{span}})\bigr)>\log 4$$

的最高分候选，最多改一处。两种尺度的分数必须在同一条证据通路上通过。`focus_first`、`focus_whole`、`focus_zoom`、`focus_loss`、`focus_wrong`、`focus_zoom_wrong` 和 `focus_oracle` 均从相同候选离线计算。最后一项使用真值，仅用于区分提议能力与裁决能力。

### 屏幕干扰作为单独的机制假设

[实现与错位滤波对照](../src/ocr_mech/interventions/spectrum.py)

`spectrum` 只在背景高频信号中检测到明显斜向峰时重读。取至多两个频带，分别做原图、抑制峰值的陷波、轻度高斯模糊和错频陷波，四者的视觉坐标相同。后两种恢复视图给出竞争读法，由原读中相同的前缀与短后缀评分。扫描至多 12 个单字母、数字或汉字替换。要求陷波与模糊的路径优势均大于 0.5，原图和错频条件均不支持改动。选至多 3 处，任意两处相隔超过 6 个 token。改动后检查完整串解码。对照包括整图重读 `screen_notch`、`screen_blur`、`screen_shift`、`screen_gray` 和去掉错频约束。同一标签的数字页和照片做配对，另报 $(方法-原读)_{\mathrm{实拍}}-(方法-原读)_{\mathrm{数字}}$。此分支目前的证据仅来自少数实拍表格。

## 三　本地应当运行哪一组

所有新方法放入 `configs/server.yaml` 的 `optional_methods`，显式指定 `--methods` 才运行，单流 `baseline` 自动加入。既有 `core`、`all` 和 `bvce` 保持原有范围。

| 使用场景 | 方法 | 需要额外权重 | 直接回答的问题 |
|---|---|---|---|
| 最快排除法 | `paddle_regions` | 无 | 原样保留文字，量化表格与公式区域校验的作用 |
| 混排保护 | `span_lines` | PP-OCRv6 | 沿水平顺序读之前确认只有一条文字带，遇到多行退回原读 |
| 首选短行算法 | `cover_lines` | PP-OCRv6 | 固定文字终点，对达到该前缀的路径求和，包含单行检查 |
| 混排扩展 | `document_fusion` | PP-OCRv6 | 额外读图对未改的表格、公式和非单行文字能否带来收益 |
| 完整分对照 | `span_fusion` | PP-OCRv6 | 局部重组两条转录，用同一缓存比较首步、整行和逐处决策 |
| 单处对照 | `boundary_sum` | PP-OCRv6 | 固定候选和视觉输入，检验共同边界前后的收益 |
| 单模型对照 | `view_fusion` | 无 | 仅改变图像尺度，比较同一模型的两次读法 |
| 短行快速迭代 | `regional_lite` | PP-OCRv6 | 原始联合分超过 $\log4$ 才改，不做两个局部重读 |
| 位置复核 | `regional` | PP-OCRv6 | 用位置敏感度否决改动，能否多保留正确转录 |
| 切分复核 | `regional_units` | PP-OCRv6 | 在相同候选上检验加分是否优于只看 token 数 |
| 右邻复核 | `right_context` | 无 | 仅通过贪心首字竞争与局部反事实可恢复多少原文 |
| 顺序复核 | `regional_right` | PP-OCRv6 | 对外部读者未改的行还能否有净增益 |
| 短行对照 | `line_evidence`、`local_evidence` | PP-OCRv6 | 相同候选与初始阈值，后者和 `regional` 的短行分支相同 |
| 额外读者对照 | `regional_ctc` | PP-OCRv6 | 把题注读者也切换为 CTC，排除特定 OCR 引擎效应 |
| 逐层机制 | `factorial`、`anchored`、`focus` | 无 | 只在需要定位错误原因或做消融时运行 |
| 特定采集域 | `spectrum` | 无 | 触发频率、局部内容收益与同源数字页损失 |

**最短回路先用 36 个公开区域或 90 条手写行。** 有新规则时只复算变化的分支，避免为所有消融重复生成。`run_matrix.py` 自动将相同清单、模型、运行配置与方法参数的原读复用。缓存匹配不保证跟踪方法源代码或原路径下被替换的模型文件。改动实现或权重后要换方法名或输出根目录。旧版缺少 `token_ids` 的缓存需重建。

```bash
# 已安装 Python 3.11/3.12 以及匹配 CUDA 的 PyTorch
python -m pip install -e '.[paddle,dev]'
export OCR_BENCH_ROOT=data/benchmarks
export OCR_MODEL_PADDLE18=/path/to/PaddleOCR-VL-1.8
export OCR_MODEL_PP6=runs/line_ctc
python scripts/build_public_mini.py --download
python scripts/run_matrix.py --models paddle18 --dataset-config configs/datasets/public_eval.yaml \
  --output-root runs/local_frozen --suites public_dev --methods paddle_regions
python scripts/score_public_mini.py runs/local_frozen/public_dev/paddle18 --methods paddle_regions
```

只测手写行时，保留安装和环境变量，跳过上面的 `build_public_mini.py` 和 `public_dev` 两步。先把 [VisCGEC](https://github.com/xiaoAugenstern/VisCGEC) 的 `dataset` 完整目录放到 `$OCR_BENCH_ROOT/raw/VisCGEC/dataset`，使用版本 `c941ace9b360111fff4cdd0da20f836af3e05b6c`。原始图像和公开标注的使用遵循各数据源条款。`prepare_line_ctc.py` 只取固定版本 `024cad6a831de75c2c3c26e711ba8c4a82ccd24b` 的三个文件并校验散列。

```bash
python scripts/audit_public_history.py --from-viscgec
python scripts/prepare_line_ctc.py
fast=runs/local_fast
python scripts/run_matrix.py --models paddle18 --dataset-config configs/datasets/public_eval.yaml \
  --output-root "$fast" --suites vis_dev --methods span_fusion,cover_lines
python scripts/score_lines.py "$fast/vis_dev/paddle18" --methods span_fusion cover_lines
python scripts/audit_cover_lines.py "$fast" --models paddle18 --suites vis_dev \
  --output "$fast/comparison.csv" --bottlenecks "$fast/misses.csv"
```

日常改算法先看 `comparison.csv` 的 `baseline`、`span_whole`、`span_first`、`cover_native` 和 `cover_lines`。各行的 `cer` 是方法值。`cer_lo/hi` 给出主方法相对该行方法的配对区间。`misses.csv` 区分已有正确候选却没选中、候选没有正确内容、原本只有符号错误。`cover_digit_count` 和 `cover_digits` 是事后回放，分别要求改动前后的十进制数字总数、顺序拼接后的数字串一致，否则保持整行原读。它们只进入对照表。两个读者的额外成本要另行计时。首轮 90 行仅用于快速检查，确认没有新回退后再扩展。本机空目录实测从生成清单到获得成对 CSV 为约 41 秒，不含数据准备和权重下载。

下面的额外单处对照和时延复测可单独运行。首次复查整套第五节的命令时也要准备上面的 `public_dev` 和手写行数据。

```bash
python scripts/run_matrix.py --models paddle18 --dataset-config configs/datasets/public_eval.yaml \
  --output-root runs/local_frozen --suites vis_dev --methods cover_lines,span_lines,span_fusion,boundary_sum,line_evidence,regional_lite,regional
python scripts/score_lines.py runs/local_frozen/vis_dev/paddle18 \
  --methods cover_lines span_lines span_fusion boundary_sum line_evidence regional_lite regional
python scripts/probe_line_support.py runs/local_frozen/vis_dev/paddle18 --match-ink
python scripts/profile_frozen.py "$OCR_BENCH_ROOT/public_mini/vis_dev.jsonl" \
  --methods baseline span_lines cover_lines --per-task 40 --repeats 3 \
  --output runs/local_frozen/time.json
```

做同一改动数的排序对照时给短行推理和评分命令都加 `local_evidence`。它与 `regional` 的短行转录相同，无需每次重复运行。`--methods` 在矩阵中使用逗号分隔，在专用计分脚本中使用空格分隔。所有脚本从仓库根目录运行。

## 四　公开样本与计分

`public_mini` 用来在本地快速决定某个机制或规则是否值得在服务器上扩大验证。它的数字一旦影响方法选择，就属于开发记录。合成图只验证单变量、反向预测、候选覆盖和算法不变量。真实图上的主指标不混入合成样本。数据目录、源图、标注、预测、模型权重均留在忽略目录，版本、样本 ID 和像素校验值随生成器保存。

| 清单 | 来源和抽法 | 用途与限制 |
|---|---|---|
| `public_dev` / `public_test` | [OmniDocBench](https://huggingface.co/datasets/opendatalab/OmniDocBench) `aa1ee96d106dbe53d0ae59474d75c6e6d9b53fec`，36 / 216 个已标框的真实块。每任务 8+4 / 48+24 个目标与简单样本。 | 前者作冒烟，后者作本地回归。每个归一化来源一块。裁框四边多留 4 像素，固定已知任务。 |
| `vis_dev`、`vis_check`、`vis_probe`、`vis_reserve` | VisCGEC 的不同来源组各取一行。分别为 90、130、130、51 行。以人工原文为目标，人工修订用于定义竞争对。 | 前两个来自历史开发和评测记录，第三个取自历史训练候选池，均用于机制分析。`vis_reserve` 已用，目标仅一行。普通行也可能含人工修改。 |
| `vis_shift`、`vis_sibling` | 在余下 55 个新来源组取 92 行复杂修改。另取 150 条本地旧组的新行，剔除重复转录和相同图像。 | 前者只报全行指标，后者只用于复验。二者以及服务器文档互斥。 |
| `hwdb_check`、`hwdb_repeat` | [CASIA-HWDB2-line](https://huggingface.co/datasets/Teklia/CASIA-HWDB2-line) 固定测试文件，按每 80 行一个文件块。64、48 个不重叠的块各取 1 组混排与纯汉字或带标点的对照。 | 每组尽量接近长度。共 128、96 行，不能视为作者独立。 |
| `vis_extent` | 64 条有修订行、32 条普通行，每组一行。来自本地已见文档的新位置。 | 规则固定后复验。独立于服务器组，与本地其他行可能同源。 |
| `hwdb_extent` | 剩余 19 个文件块，每层每块至多 4 行，共 11 条混排和 76 条普通行。 | 规则固定后复验，保留严重漏读和错标疑例。 |
| `vis_cover` | [VisCGEC](https://github.com/xiaoAugenstern/VisCGEC) 96 条可定位修改、96 条普通行，每个本地旧来源取一条新行。 | 前缀比较规则固定后才读。按 ID、像素、转录与已用行去重，与服务器组隔离。 |
| `screen_repeat` | 固定原清单后再取 32 个不同的配对屏摄区域，正文与表格各 8 个目标、8 个简单。 | 这些区域的数字版已经参与本地开发。上框否决来自本批反例。 |
| `screen_check` | [Real5 屏幕实拍](https://huggingface.co/datasets/PaddlePaddle/Real5-OmniDocBench) 36 个 `public_test` 区域的配对照片。用 SIFT 和 RANSAC 配准，保存裁框与原图校验值。 | 配准失败不可直接移用数字页标签。不能把配对照片当作额外的独立文档。 |
| `hme_dev`、`hme_check` | [OCRBench](https://huggingface.co/datasets/echo840/OCRBench) 中 100 张 HME100K 手写公式，25 / 75。 | 小样本域外检查，参考转录存在等价写法。 |
| `funsd_pairs` | [FUNSD](https://guillaumejaume.github.io/FUNSD/) 官方测试页，每页提取数字字段和单词各一个。 | 50 页 100 个短字段，检验触发范围。绝大多数短于中文行策略需要的长度。 |

**文档隔离。** 先按归一化文件名关联页号、PDF 和同源文件，剔除 [12 份旧清单](../configs/datasets/public_mini.yaml) 涉及的 769 个页索引，再按种子 20261226 和固定配额挑选稀缺类型。筛除重复转录，检查页面、像素和文档组。定义见 [public_mini.py](../src/ocr_mech/data/public_mini.py)。文字目标为中英混排或数字密集，表格目标为含跨行或跨列，公式目标为长度 70–300 且含下标、上标、分式、根式或环境。简单组按短且少结构选，无需知道原模型答对与否。`--check-history` 需要旧清单，仅重建则用分发的 lock。历史身份只能按可用元数据排查，无法保证与预训练数据隔离。

**两个独立的风险分母。** 按标注定义目标与简单组，另在每个组内统计原读全对的数量、保持率和全对变错数。简单组中也会有错，目标组中也有全对。主指标每条样本等权。CER 去除空白、统一 NFC，另外去掉非内容符号重算。表格对称解析跨行列标记，单列 TEDS、TEDS-S 和非法率。公式保留内容及作用域，单列 token 编辑率、去编号主体和可选 MathML。原始预测及异常样本都保留。格式分、辅助识别器直接输出和使用真值挑候选的上界单列。见 [指标实现](../src/ocr_mech/metrics/public_mini.py)和[逐处归类](../src/ocr_mech/metrics/faithful.py)。

**不确定性。** 全部方法按 ID 与同一原读成对。以来源组为单位重采样 10,000 次，报告方法减原读的百分位 95% 区间，不把同页区域当独立观测。一个来源只要有一个原本正确的区域变错就记该组发生破坏。用 Clopper–Pearson 单侧 95% 上界描述破坏风险。零次破坏时，上界是 $1-0.05^{1/n}$。即使观察 24 个独立全对组零退化，上界也有 11.7%。要降到 1% 以下至少需 299 个独立全对组。多重开发比较未作校正，均作探索解释。


## 五　完整复查命令

以下均为 Bash。先完成第三节的数据准备，切换第二个模型须提供本地目录。模型和所有标注的使用遵循各自许可。已带锁的屏幕实拍裁框不依赖重新配准，只有创建新配准索引时用到 OpenCV。FUNSD 官方压缩包为可选项。手写分歧分析依赖中文字体，合成部分在字体变化后需重新跑。

```bash
export OCR_MODEL_PADDLE16=/path/to/PaddleOCR-VL-1.6
python scripts/audit_public_history.py --from-viscgec --with-extent
python scripts/build_hwdb_check.py --download --with-extent
python scripts/build_hme.py --download
python scripts/build_screen_check.py --download
# python scripts/build_funsd_pairs.py --zip /path/to/dataset.zip

out=runs/local_frozen
data_cfg=configs/datasets/public_eval.yaml
lines=vis_dev,vis_check,vis_probe,vis_reserve,vis_shift,vis_sibling,hwdb_check,hwdb_repeat,vis_extent,hwdb_extent
methods=cover_lines,span_lines,span_fusion,boundary_sum,line_evidence,local_evidence,regional,regional_lite,regional_units,right_context,regional_right,hncd_v2_full,bvce_c3e
python scripts/run_matrix.py --models paddle18,paddle16 --dataset-config "$data_cfg" \
  --output-root "$out" --suites "$lines" --methods "$methods"
for s in ${lines//,/ }; do
  for m in paddle18 paddle16; do
    python scripts/score_lines.py "$out/$s/$m" --methods ${methods//,/ }
  done
done
```

需要比较省去某一步是否更好，优先在已经生成的同一候选上打分。`compare_line_rules.py` 按 ID、文档组、推理配置和候选检查配对。`vis_check` 和 `vis_probe` 不能含同一文档。`compare_span_rules.py` 在六套清单合并时把同源多行绑在一组重采样。下面的标注实验与合成实验不需要在每轮算法迭代时重跑。

```bash
folders=("$out/vis_dev/paddle18" "$out/vis_check/paddle18" "$out/vis_probe/paddle18" \
         "$out/vis_check/paddle16" "$out/vis_probe/paddle16")
python scripts/probe_annotated_lines.py "${folders[@]}"
python scripts/summarize_annotated_lines.py "${folders[@]}" \
  --output "$out/handwriting-probe.csv" --boundaries "$out/retokenization.csv" --coverage "$out/coverage.csv"
python scripts/probe_annotated_lines.py "${folders[@]}" --candidates
for d in "${folders[@]}"; do
  python scripts/score_lines.py "$d" --candidate-probe --methods ${methods//,/ }
done
python scripts/compare_line_rules.py "$out" --output "$out/line-paired.csv"
python scripts/compare_line_fusion.py "$out" --output "$out/whole-paired.csv"
python scripts/compare_span_rules.py "$out" --compare hncd_v2_full bvce_c3e \
  --output "$out/span-paired.csv" --retention "$out/span-retention.csv"
python scripts/compare_span_rules.py "$out" --suites vis_extent hwdb_extent \
  --compare hncd_v2_full bvce_c3e --output "$out/extent-paired.csv" --retention "$out/extent-retention.csv"
python scripts/probe_span_decisions.py "$out" --output "$out/span-stops.csv" \
  --target-output "$out/span-targets.csv"
python scripts/probe_span_decisions.py "$out" --suites vis_extent hwdb_extent \
  --output "$out/extent-stops.csv" --target-output "$out/extent-targets.csv"
for s in vis_sibling hwdb_repeat; do
  python scripts/compare_line_rules.py "$out" --suites "$s" --output "$out/$s-paired.csv"
done
python scripts/probe_merge_control.py "$out" --output "$out/merge-control.csv"
python scripts/probe_handwriting_neighbor.py "$out" --output "$out/handwriting-neighbor.csv"
python scripts/probe_handwriting_neighbor.py "$out" --suites vis_sibling \
  --output "$out/sibling-neighbor.csv"
mini="$OCR_BENCH_ROOT/public_mini"
python scripts/measure_glyph_pairs.py "$mini/vis_check.jsonl" "$mini/vis_probe.jsonl" \
  --models paddle18 paddle16 --work "$out/glyph" --output "$out/glyph-mechanism.csv"
python scripts/probe_word_neighbor.py "$mini/vis_check.jsonl" "$mini/vis_probe.jsonl" \
  --work "$out/neighbors" --output "$out/word-neighbor.csv"
```

三任务只跑 `public_dev` 就能检验路由和预算。扩展到实拍时数字页和实拍页的所有配对方法都要完成。`--mathml` 额外需要 Node 和 KaTeX，使用固定模块解析已生成的 LaTeX，不调用任意外部 TeX 程序。可去掉安装、导出路径和 `--mathml`，其余指标保留。

```bash
npm install --prefix runs/eval katex@0.16.47
export NODE_PATH="$PWD/runs/eval/node_modules"
blocks=cover_lines,span_lines,span_fusion,boundary_sum,regional,regional_units,paddle_regions,right_context,bvce_c3e,focus,spectrum,view_fusion
python scripts/run_matrix.py --models paddle18 --dataset-config "$data_cfg" \
  --output-root "$out" --suites public_dev,public_test,screen_check,hme_dev,hme_check --methods "$blocks"
for s in public_dev public_test hme_dev hme_check; do
  python scripts/score_public_mini.py "$out/$s/paddle18" --mathml --methods ${blocks//,/ }
done
python scripts/score_public_mini.py "$out/screen_check/paddle18" --paired-clean "$out/public_test/paddle18" \
  --mathml --methods ${blocks//,/ }
python scripts/export_frozen_results.py "$out" --output "$out/metrics.csv"
```

计分命令按最后一次指定的方法重建报告。历史方法的本地重计还需旧清单和预测，单独使用 `scripts/audit_public_history.py` 与 `scripts/compare_frozen_history.py`。`--regional run` 使用缓存基线执行题注复核，`--regional read` 仅重计。没有旧数据时仍可完整复现新方法。


### 5.1　跨架构与同读者对照

[文字接口](../src/ocr_mech/adapters/context_lines.py)支持 OvisOCR3 的原始视觉嵌入和完整因果语言模型前向。表格、公式的 Paddle 逻辑不对该模型开放。检查脚本把同一条参考路径与 EOS 分别交给重放函数和模型完整前向，均为单样本，比较每一项对数概率。每模型 3 行实测最大绝对差为 0，仅覆盖所抽路径。该检查独立于候选选择。OvisOCR3 主权重 SHA-256 为 `aa2311c6b22b07cf3afe9aac6e8bcb02a2b19dd8671b2a91d0b144071577e600`，词表为 `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42`。

```bash
export OCR_MODEL_OVISOCR3=/path/to/OvisOCR3
transfer=vis_check,vis_probe,vis_shift,vis_sibling,hwdb_check,hwdb_repeat,vis_extent,hwdb_extent
python scripts/run_matrix.py --dataset-config "$data_cfg" --models ovis --methods span_fusion \
  --suites "$transfer" --output-root "$out"
for s in ${transfer//,/ }; do
  python scripts/score_lines.py "$out/$s/ovis" --methods span_fusion
done
for m in paddle18 paddle16 ovis; do
  python scripts/check_span_replay.py "$out/vis_check/$m"
done
python scripts/compare_span_rules.py "$out" --models paddle18 paddle16 ovis \
  --output "$out/transfer.csv" --retention "$out/span-retention.csv"
python scripts/compare_span_rules.py "$out" --models paddle18 paddle16 ovis --suites vis_extent hwdb_extent \
  --output "$out/transfer-extent.csv" --retention "$out/extent-retention.csv"
python scripts/probe_handwriting_neighbor.py "$out" --models ovis --output "$out/ovis-neighbor.csv"
python scripts/probe_handwriting_neighbor.py "$out" --models ovis --suites vis_sibling \
  --output "$out/ovis-sibling-neighbor.csv"
python scripts/compare_neighbor_models.py "$out" --output "$out/cross-neighbor.csv"
python scripts/probe_crossed_merges.py --work "$out/crossed" --output "$out/crossed-merges.csv"
python scripts/probe_span_decisions.py "$out" --models ovis \
  --output "$out/ovis-span-stops.csv" --target-output "$out/ovis-span-targets.csv"
python scripts/probe_span_decisions.py "$out" --models ovis --suites vis_extent hwdb_extent \
  --output "$out/ovis-extent-stops.csv" --target-output "$out/ovis-extent-targets.csv"

python scripts/run_matrix.py --dataset-config "$data_cfg" --models paddle18 --methods view_fusion \
  --suites "$transfer" --output-root "$out"
python scripts/compare_span_rules.py "$out" --models paddle18 --compare view_fusion \
  --output "$out/views-paired.csv"
python scripts/compare_span_rules.py "$out" --models paddle18 --compare view_fusion \
  --suites vis_extent hwdb_extent --output "$out/views-extent-paired.csv"
# 如已有旧版真实区域的图像、清单与基线缓存，另跑以下对照。
# python scripts/compare_frozen_history.py --models paddle18 --span run --views run --document run --output runs/transfer
```

**改动数配平。** `--retention` 在整组上先计算主方法改动行数。把首步规则和整行规则各自的最佳分差由大到小排序，取同样多的行，分数相同时按 ID 保持确定性。首步内部以入选末行的分差为公共门槛。排序不读取真值。只在原读全对的行上统计有损组，比较单侧有损组数的两个方向。数值较小时双侧精确检验仍可能不显著，逐项报告。

**同图合词交叉实验。** [生成器](../src/ocr_mech/data/paired_glyphs.py)只读两张词表，种子 20261226。每个末字取一对相反合并的字串。两种真值、左右相同邻字，三种输入为原图、模糊左邻和模糊右邻。若字体改变，须更换 `--work`。本次 36 px 字体的 SHA-256 为 `d79c55e68b1131eea0cc1c47be4f572d964f28c682e143db2ad09c1e4cb07a3f`。同一末字的两个真值先平均，随后按末字重采样。它只检验机制，不能计入转录精度。

### 5.2　从邻字干预到可见前缀比较

在完成第五节和 5.1 后运行。`data_cfg`、`out`、`mini`、`transfer` 沿用前文。`--with-cover` 也会验证前几批来源。矩阵只补缺失的方法。再次评分会重写相应的 `line_report.json` 或 `public_report.json`，保留每个阶段导出的 CSV。下方将混排直接测量单独放进 `doc`，防止覆盖之前的对照报告。

```bash
python scripts/audit_public_history.py --from-viscgec --with-cover
python scripts/build_screen_check.py --repeat --download
python scripts/run_matrix.py --dataset-config "$data_cfg" --output-root "$out" \
  --models paddle18,paddle16,ovis --methods span_fusion,cover_lines --suites "$transfer,vis_cover"
for m in paddle18 paddle16 ovis; do
  python scripts/score_lines.py "$out/vis_cover/$m" --methods span_fusion cover_lines
done
python scripts/probe_span_decisions.py "$out" --suites vis_cover --models paddle18 paddle16 ovis \
  --output "$out/cover-stops.csv"
python scripts/decompose_crossed_merges.py --work "$out/crossed" --output "$out/crossed-terms.csv"
python scripts/probe_neighbor_mass.py "$out" --output "$out/neighbor-mass.csv"
python scripts/probe_prefix_mass.py "$out" --output "$out/prefix-mass.csv"
python scripts/explain_cover_changes.py "$out" --output "$out/cover-changes.csv"
python scripts/audit_cover_lines.py "$out" --output "$out/cover-audit.csv" \
  --bottlenecks "$out/bottlenecks.csv"
for batch in previous extent fresh; do
  args=()
  if [[ "$batch" == extent ]]; then args=(--suites vis_extent hwdb_extent); fi
  if [[ "$batch" == fresh ]]; then args=(--suites vis_cover); fi
  python scripts/compare_span_rules.py "$out" --models paddle18 paddle16 ovis \
    --minimal --compare cover_lines "${args[@]}" --output "$out/cover-$batch.csv"
done
python scripts/profile_frozen.py "$mini/vis_check.jsonl" --methods baseline span_lines cover_lines \
  --per-task 40 --repeats 3 --output "$out/time-cover.json"

python scripts/run_matrix.py --dataset-config "$data_cfg" --models paddle18 --output-root "$out" \
  --methods view_fusion --suites vis_cover
python scripts/compare_span_rules.py "$out" --models paddle18 --suites vis_cover \
  --minimal --compare cover_lines view_fusion --output "$out/views-fresh-paired.csv"
python scripts/audit_cover_lines.py "$out" --models paddle18 --include-views \
  --output "$out/view-audit.csv" --bottlenecks "$out/bottlenecks-view.csv"
python scripts/probe_line_beam.py "$out" --model paddle18 --output "$out/beam.csv"

doc=runs/local_document
python scripts/run_matrix.py --dataset-config "$data_cfg" --models paddle18 --output-root "$doc" \
  --methods cover_lines,view_fusion,document_fusion \
  --suites public_dev,public_test,screen_check,screen_repeat,hme_check
for s in public_dev public_test hme_check screen_check screen_repeat; do
  pair=()
  if [[ "$s" == screen* ]]; then pair=(--paired-clean "$doc/public_test/paddle18"); fi
  python scripts/score_public_mini.py "$doc/$s/paddle18" \
    --methods cover_lines view_fusion document_fusion --mathml \
    --frame-check "$OCR_BENCH_ROOT" "${pair[@]}"
done
python scripts/export_frozen_results.py "$doc" --output "$doc/document.csv"
```

`probe_line_beam.py` 只作上限和搜索诊断。空白与重复字按 CTC 前缀递推，每帧保留空白和 8 个非空白高分标签，最多保留 8 个合并前缀，另保留原读与辅助贪心。重排前重新计算不裁剪词表的 CTC 路径分。`two` 只取同一批两端，`beam8` 允许新整行。`plus_*` 在主规则保留原读且赢家是新提议时才试一次。`plus_cover_pool` 要求赢家的联合权重大于所有其余候选总权重的四倍。带 `oracle` 的行借助真值挑选，只解释候选覆盖。`--cached` 禁止触发新推理，缓存指纹改变须单独检查。`probe_neighbor_mass.py` 需要之前的 `handwriting_neighbor.json`，`decompose_crossed_merges.py` 需要相同 `--work` 中的配对图及分数。

## 六　服务器只做预定验证

服务器保留 `server_vis` 与 `server_fresh`。前者来自历史候选池中余下的 112 个文档组共 180 行，含 57 条有标注的修改行，排除本地清单和旧 LoRA 烟测涉及的整个 729 组。它未参与本轮方法选择，历史上已列入训练候选文件，需核查后续有无使用这些样本训练。后者按来源和 [OmniDocBench 锁文件](../configs/datasets/public_mini.lock.json)排除真实旧清单及此次本地小集，保留 570 页、517 个来源组的全部 7,562 块。按同样的难度规则作次级分析，文字、表格、公式各有目标 1,011、25、187，简单 1,024、63、82，其他块仍进主分母。

```bash
data_cfg=configs/datasets/public_eval.yaml
server=runs/server_frozen
methods=cover_lines,span_lines,span_fusion,boundary_sum,line_evidence,regional_lite,regional_units,bvce_c3e
python scripts/run_matrix.py --dataset-config "$data_cfg" --models paddle18 \
  --suites server_vis,server_fresh --output-root "$server" --methods "$methods" --dry-run
# 已准备本地两套权重。服务器缺少的 OmniDocBench 页可按固定版本下载。
python scripts/run_matrix.py --dataset-config "$data_cfg" --models paddle18 \
  --suites server_vis,server_fresh --output-root "$server" --methods "$methods" --download-omnidoc16
python scripts/score_lines.py "$server/server_vis/paddle18" \
  --methods cover_lines span_lines span_fusion boundary_sum line_evidence regional_lite regional_units bvce_c3e
python scripts/score_public_mini.py "$server/server_fresh/paddle18" \
  --methods cover_lines span_lines span_fusion boundary_sum line_evidence regional_lite regional_units bvce_c3e
python scripts/compare_span_rules.py "$server" --models paddle18 --suites server_vis \
  --compare cover_lines span_lines bvce_c3e --output "$server/line-paired.csv" --retention "$server/retention.csv"
python scripts/audit_cover_lines.py "$server" --models paddle18 --suites server_vis \
  --output "$server/risk.csv" --bottlenecks "$server/coverage.csv"
python scripts/export_frozen_results.py "$server" --output "$server/metrics.csv"
```

若需要验证混排扩展，使用单独根目录保存重读时延。它沿用已经下载的页和固定清单。

```bash
doc_server=runs/server_document
python scripts/run_matrix.py --dataset-config "$data_cfg" --models paddle18 \
  --suites server_fresh --output-root "$doc_server" \
  --methods cover_lines,view_fusion,document_fusion
python scripts/score_public_mini.py "$doc_server/server_fresh/paddle18" \
  --methods cover_lines view_fusion document_fusion --frame-check "$OCR_BENCH_ROOT"
```

可先给矩阵加 `--ratio 0.1` 检查显存、时延与缺页。实际清单在各套件的 `ratio_0.1_*` 子目录。试跑 24 行和 895 个文档块属于全量的一部分，不依试跑结果重调规则。全量与试跑目录分开，不合并分母。两种规模均已在本机用 `--dry-run` 检查，未运行服务器推理。Paddle 1.6 单独重复并分表。本地的 OvisOCR3 迁移只验证了手写短行。跨架构表格与公式尚未验证。

## 七　验收与记录

- 环境为 Python 3.11.15、PyTorch 2.13 / CUDA 13.0、Transformers 5.14.1，单卡 RTX 5070 Ti 16 GB。冻结 BF16，SDPA，原生贪心，`longest_edge=1003520`，文字 / 表格 / 公式上限 512 / 4096 / 1024。矩阵种子 20261224，采样和组间重采样种子 20261226。两版主权重 SHA-256 分别为 1.8 `f81de9c1db9fa5efcc0e7b330ae139303293706c071bbaeea2b0e8cd21c66b61` 和 1.6 `85a479d506a11e724e7285d395c551be69f41dbc16b6342d3cacfb189aed71db`。部署时再检查 tokenizer、处理器及模板版本。
- `python -m pytest -q` 覆盖旧功能、切分、对齐、决策回退、统计口径和同候选重放。ToyAdapter 按 `behavior`、`exp1`、`exp2`、`exp3`、`exp4` 顺序验收，种子 20261223，`glyph-v1`，72 张基线与四个干预阶段均完成。旧 [Paddle 1.6 烟测](records/2026-12-23.md)的 72 张均正确，只有有限模板。本轮另跑 1.6 的手写、三任务和局部干预，未将旧四阶段作为新的重复结果。
- 计时用 `profile_frozen.py` 重新读取图像与执行原读，预热后轮换方法顺序，每次测量前后同步设备。记录原读和最终预测散列，确认不同方法使用相同的原读。模型加载、预热与离线打分不计。计时表中的倍率为成对总时长比，不能用缓存文件中重打分阶段的耗时相除。


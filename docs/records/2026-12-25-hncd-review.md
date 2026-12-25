# HNCD 与 HNSD 的 ICLR 2027 模拟评审

2026-12-25 · 复核版本 `4696b96` · [方法与原表](2026-12-25-hncd.md) · [早期机制复核](2026-12-24-review.md)

**综合意见偏拒稿，建议继续研究。** 三个模型在同一批英文扰动词上的净收益有说服力。我的主要疑问是，换成更简单的词长惩罚或通用视觉对比解码，在相同误伤率下能否得到一样的收益。能回答这个问题，再解释为何方向和分词会共同影响读图，才有机会把一个实用技巧写成有普适价值的研究。以下是对仓库证据的评估，未见完整投稿稿件，也不预测录用决定。

## 能够支持的结论

对照 [mini 配置](../../configs/hncd_mini.yaml)，在 `runs/hncd_eval` 的六份文件中，各有相同的 375 个唯一 ID，共 183 个组。沿用[当前评分](../../scripts/eval_mini_suite.py)，同一标注做前后配对。每个来源内按 `group_id` 有放回抽样 20,000 次，每次用总命中差除以总标注数。下表为百分点和探索性 95% 百分位区间。三个模型共用图像，两款 Paddle 来自同一系列。区间只反映样本变化，未校正多重比较，也不含选超参和模型变化的不确定性。

| 模型 | CHAOS 命中 / 104 | 新命中 / 丢失 | CHAOS 差值与区间 | VisCGEC 差值与区间，74 处 |
|---|---:|---:|---:|---:|
| Paddle 1.6 | 16 → 27 | 12 / 1 | +10.58 [4.04, 17.82] | +1.35 [−2.82, 6.06] |
| Paddle 1.8 | 30 → 42 | 14 / 2 | +11.54 [4.67, 18.69] | +2.70 [0.00, 6.94] |
| OvisOCR3 | 9 → 16 | 8 / 1 | +6.73 [2.83, 11.32] | +4.05 [−5.00, 12.68] |

- **最可靠的发现**是 50 页、88 个裁块中的英文扰动词命中增加。[CHAOS-Bench](https://github.com/Tencent-Hunyuan/HunyuanOCR/tree/main/benchmarks/CHAOS-Bench) 在学术页面上人工注入字符扰动。这里使用标注框辅助裁块，不能推断整页自然错误率。将英文命中改为两侧不紧邻英文字母，三个净增仍有 11、11、7 处。中文手写 60 行的整行完全正确数（去空白）分别为 35→37、39→39、29→30。
- **纠正先验与引入新错同时发生。** CHAOS 上原先只命中常见词的样本中，分别有 10、12、5 处变为命中可见词，另有 6、4、4 处变成两者都没命中。现有规则在整个裁块查子串，两者都出现时算命中。还发现 `chaos_blk_131_s0` 的两候选同为 `photoelectrons`。应保留原协议作横向对照，另报位置对齐、剔除无冲突标注后的结果，以及同块其他文字的损伤。
- **跨任务无损尚未成立。** 表格共 49 块、16 组，含同页清晰和实拍版本以及重复合成版式。Paddle 1.6 的平均 TEDS-S 增加 0.287 分，但有一胜一负，`real5_blk_table0_docstructbench_llm-raw-scihub-o.O-bf03175144.pdf_4` 从 78.52 降到 77.18。Ovis 的 TEDS 下降 0.349 分。Paddle 1.8 的 Real5 CER 上升 0.282 个百分点，区间 [−0.195, 0.877]。要主张代价足够小，需要提前给出可接受的误伤上限及非劣性检验。
- **自家基线有竞争力。** 对同一批 13 张清晰冲突图，用原任务的整句或整表 exact 重评。按原模型、HNCD、[旧 Top-10 门控](2026-12-24-mitigation.md) 排列，Paddle 1.6 为 6、8、11，1.8 为 7、8、12。重模糊正常图上 1.8 为 12、11、9。不同运行的 1.6 模糊基线相差一张，清晰冲突的两套基线逐图 exact 一致。这个小集只能提示收益与误伤的权衡，不能排出全局优劣。

## 三位审稿人会追问什么

### 评审一，方法新意与强基线

[Do VLMs Read or Rewrite?](https://aclanthology.org/2026.findings-emnlp.1368/) 已研究转录改写。[VCD](https://openaccess.thecvf.com/content/CVPR2024/papers/Leng_Mitigating_Object_Hallucinations_in_Large_Vision-Language_Models_through_Visual_Contrastive_CVPR_2024_paper.pdf) 已对比原图和退化图。[Reading or Guessing?](https://arxiv.org/html/2605.27750v2) 在 OCR 上比较了有图与去图的解码。[CHASD](https://arxiv.org/abs/2605.23344) 研究按步触发和局部视觉扰动。忽略 ε 时，HNCD 的分数就是 (1+α) log p_s − α log p_d。最值得主张的增量是 OCR 的阅读方向能否指导参考分支构造，以及多字门控是否能改善收益与误伤的权衡。

**决定性对比**是在相同解码器上跑贪心、直接惩罚多字候选、去图对比、标准 VCD、投影后等强度噪声、横向和纵向空心核。保留各方法原版，再固定相同门控和分数只换参考分支。横纵核要匹配扰动强度，另做去门控、置信度门控和只改 ε。开发集选点，在新测试集同时报告可见词召回、正常与退化 CER、同块非目标错误、每秒输出 token 和峰值显存。若简单惩罚在相同误伤下追平，空间机制的主张应下调。

### 评审二，机制与可证伪预测

[From Retrieval to Recognition](https://arxiv.org/abs/2609.21543) 已在包括 Paddle 1.6 的模型上做 OCR 头定位与干预。这里最有价值的线索是[屏蔽目标视觉区域和屏蔽前缀的差别](2026-12-24-review.md)。Paddle 1.6 入选的 27 张改写图中，四个 L13 头经前者干预有 14 张首分歧偏好翻转，后者为 0。这支持视觉位置参与错误，尚不能判断该位置究竟编码了字形还是上下文。

1. 早期 Paddle 1.6 的清晰正文冲突 48 张中，11 张改写和 37 张忠实的 `bpe_merged` 全为真。[实现](../../src/ocr_mech/experiments/cross_task.py#L149) 对孤立字符串分词。原文的 94/94 缺少可追溯的逐步生成 ID 和匹配分母。应测量给定同等词频、视觉相似度、长度和前缀时，不同切分条件下的改写风险。
2. [水平核](../../src/ocr_mech/interventions/spatial_contrast.py#L33) 同时变换整行，每个内点仍进入两个邻居，边界还会复制。视觉编码后的特征也可能已融合跨行信息。局部路径上没有竖向卷积，推不出中心字信息被删除或表格结构绝对安全。
3. 预先固定目标字框、画布、处理后坐标和生成前缀，独立切换目标字与后文语境。测完整候选到共同后缀的概率及自由生成。对同一局部真值，检验 HNCD 是否降低无关语境诱导的改写，同时保留目标真值改变时的响应。再用模型确实能读的竖排样本，检验优势是否随阅读方向从横核转到纵核。若竖排基线太差，该检验无法判别。

**可直接检验的解码上限。** 在同一前缀及原图 logits 下，设原图第一名概率为 m，另一候选为 p。对默认 α=2、ε=0.001，将分数取指数。利用参考概率在 [0,1] 内，任何候选要反超都必须满足

$$
p((p+ε)/ε)^2 \ge m((m+ε)/(1+ε))^2.
$$

因为 p ≤ 1−m，解等号可得 m > 0.99074767（约 99.075%）时任何参考分布都无法改变贪心第一名。m=0.9 时，p 至少约为 0.00835 才有机会。该界只适用于当前一步。记录每个目标首分歧时的概率，将失败拆成门控未开、理论不可翻转、允许翻转但参考无效、首步翻转但整词仍错。已有输出缺少概率，无法把未救回比例归因给其中任何一类。

### 评审三，实验有效性与可复现性

- [推理脚本](../../scripts/run_spatial_contrast_eval.py#L105) 的基线使用 `model.generate`，HNCD 手写双路循环。[α=0 会直接返回原生生成](../../src/ocr_mech/interventions/spatial_contrast.py#L123)。三模型各有 8、5、9 块记录为零改动但文本不同，含 Paddle 1.6 的一处 CHAOS 新命中。计数发生在 EOS 检查之后，单凭日志不能确定原因。加同循环单路、双路禁用打分和双路相同特征对照，核对逐步 logits、EOS、位置编号与解码长度。1.014× 是这批数据的墙钟比，不能外推为计算量仅增加 1.4%。
- mini 的 dev、lock、pool 三份清单按组确实不交叉。但 39 块合成控制图来自旧实验，[此前记录](2026-12-24.csv)也包含手写 1917_3 和 2119_5。宜写“按组留出，部分样本在前期研究中使用过”。没有证据说明 HNCD 在 lock 上调了参。
- **全量运行前先修数据切分。** 按 [full 配置](../../configs/hncd_full.yaml) 和当前本地原始数据复放页级抽样，[CHAOS 分桶](../../scripts/build_mini_suite.py#L393) 在 dev=0 时每桶仍先取一页，选中 497 页，其中 47 页属于 mini dev。[OmniDoc 在排序后只取奇数位](../../scripts/build_mini_suite.py#L651)，328 个可选组最终选 164 对。其清晰页中 138 张原图路径已在 [HNSD 默认训练池](../../configs/hnsd_train.yaml) 中。VisCGEC 选出 205 行，与该池重叠 71 个组编号，图像路径重叠 0，需核对跨 split 编号语义。[full 的组隔离检查](../../scripts/build_full_benchmark.py#L70) 只检查本次生成的池。此风险属于未来训练评测，未影响已冻结的 HNCD mini 结果。
- 实际临时全量构建在 [OmniDoc 裁块保存](../../scripts/build_mini_suite.py#L734) 出现 `OSError 36 File name too long`。以上是选页数，未完成全量推理。建议采用稳定短文件名并保留原页映射，统一划分后锁定各清单的交集检查和指纹。
- [HNSD](../../scripts/train_hnsd.py#L198) 使用真值前缀，退化增强只进入蒸馏臂，零错字臂还过滤样本。当前可称为教师强制下的自蒸馏设计，缺少训练后对照。将同数据、同增强、同更新数的 SFT、SFT + 原模型 KL、SFT + HNCD KL 对齐。零错字另设同样本对照。保留冻结主干，单独计量适配器的训练与推理成本。

## 建议顺序与改判条件

1. 修复切分与解码等价性。用新文档作最终验证，旧 mini 作为已知结果。先做词长惩罚与通用对比解码对照。
2. 若在预先约定的误伤预算内，横核在两类架构上均超过最强对照，并且变化随可读文字方向或局部证据而动，我会明显上调对方法新意和机制的评价。若只在英文注入扰动上成立，就将结论限定于该场景。
3. 确认教师有独立增益后再做 HNSD。表格暂作副作用检查。结构因果机制仍只有[一个阳性家族](2026-12-24-review.md)，适合独立研究。

## 复算主要数字

在仓库根目录用项目环境运行下列 Python。依赖本地预测和清单，未重新推理。最后一段跳过裁图，只检查页级划分。

```python

import random
import sys
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml

sys.path.insert(0, "scripts")
import build_mini_suite as b
import eval_mini_suite as e


def load(path):
    rows = e.load_jsonl(Path(path))
    d = {r["sample_id"]: r for r in rows}
    assert len(rows) == len(d)
    return d


mini = Path("data/benchmarks/mini_suite")
lock, dev, pool = [load(mini / f"{k}.jsonl")
                   for k in ("mini_paddle_lock", "mini_paddle_dev", "train_pool")]
sets = [{r["group_id"] for r in d.values()} for d in (lock, dev, pool)]
assert len(set.union(*sets)) == sum(map(len, sets))

for model in ("paddle16", "paddle18", "ovis"):
    base, new = [load(f"runs/hncd_eval/{model}_lock_{k}.jsonl") for k in ("base", "hncd")]
    assert base.keys() == new.keys() == lock.keys()
    print(model, "zero", sum(new[s]["triggers"] == 0 and base[s]["pred"] != new[s]["pred"]
                             for s in lock))
    for src in ("chaos_bench_block", "viscgec"):
        groups = defaultdict(lambda: np.zeros(2))
        pairs = []
        for s, r in lock.items():
            if r["source"] != src:
                continue
            for sp in r["spans"]:
                x, y = [e.score_q1_spans(dict(r, spans=[sp]), p[s]["pred"])[1]
                        for p in (base, new)]
                pairs.append((x, y))
                groups[r["group_id"]] += [y-x, 1]
        a, c = np.array(pairs).T
        idx = np.random.default_rng(20261225).integers(len(groups), size=(20000, len(groups)))
        diff, n = np.array(list(groups.values()))[idx].sum(axis=1).T
        print(src, a.sum(), c.sum(), (c>a).sum(), (c<a).sum(),
              np.percentile(100*diff/n, [2.5, 97.5]))

cfg = yaml.safe_load(Path("configs/hncd_full.yaml").read_text())["dataset_build"]
rng = random.Random(cfg["seed"])
with patch.object(b, "crop_chaos_strips", return_value=[]):
    chaos = b.build_chaos(rng, cfg["chaos_dev_pages"], cfg["chaos_lock_pages"])[1]
vis = b.build_viscgec(rng, cfg["viscgec_typo_dev"], cfg["viscgec_typo_lock"],
                      cfg["viscgec_norm_dev"], cfg["viscgec_norm_lock"])[1]
with patch.object(b.Image, "open") as image, patch.object(b, "poly_to_bbox", return_value=None), \
        patch.object(b, "detect_screen_page_quad", return_value=None):
    image.return_value.__enter__.return_value.convert.return_value.size = (1, 1)
    pages = b.build_omnidoc_and_real5(rng, cfg["omnidoc_dev_pages"], cfg["omnidoc_lock_pages"])[1]
for rows in (chaos, vis, [r for r in pages if r["source"] == "omnidocbench"]):
    g = {r["group_id"] for r in rows}
    images = {r["image"] for r in rows}
    print(rows[0]["source"], len(rows), "dev groups", len(g & sets[1]),
          "pool groups", len(g & sets[2]), "pool images",
          len(images & {r["image"] for r in pool.values()}))
```

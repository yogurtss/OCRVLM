# 复算传统字形与冻结 VLM 的对照

[实验结论和反例](2026-12-28-classical-results.md) · [英文主比较](2026-12-28-classical-plan.md) · [中文行](2026-12-28-hanzi-plan.md) · [自然字距](2026-12-28-classical-flow-plan.md) · [重复字母补查](2026-12-28-classical-insert-plan.md)

## 用一张图

从仓库根目录使用现有 Python 3.11 虚拟环境。单图入口只需要模型、本地字体和图片。下列示例使用本次生成的测试图，换成自己的图片路径即可。未生成测试图时，可先运行下方的四条 `build_` 命令。

```bash
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="src:runs/tri_audit/registration_deps:runs/tri_audit/dataset_scores/deps:${PYTHONPATH:-}"
export OCR_MODEL_PADDLE16=runs/local-model
export OCR_MODEL_PADDLE18=/mnt/g/models/paddleocr-vl-18
export OCR_MODEL_OVISOCR3=/mnt/g/models/OvisOCR3
export OCR_MODEL_PP6=runs/tri_audit/pp6
export OCR_FONT=/mnt/c/Windows/Fonts/msyh.ttc
base=runs/classical
en="$base/pages/transfer/transfer_034_constan.ttf_0_OX.png"
zh="$base/pages/hanzi/hanzi_10_Deng.ttf_14_altered.png"
python scripts/read_classical.py --model paddle18 --method guided "$en"
python scripts/read_classical.py --model paddle18 --method hanzi_guided "$zh"
same="$base/pages/insert/insert_13_bahnschrift.ttf_normal.png"
python scripts/read_classical.py --model paddle16 --method guided "$same"
python scripts/read_classical.py --model paddle16 --method guided --extra-font /mnt/c/Windows/Fonts/bahnschrift.ttf "$same"
```

每幅图输出一行 JSON。`original` 为首稿，`pred` 为最终文本。`edits` 是实际修改，`scores` 记录参与复核的分差和排名，`alternative` 是有第二稿时的独立转录。不同方法只提供用到的字段。可一次传入多图，复用模型和字库。`seconds` 计单图读图和复核，不含最初加载 VLM，首次使用字库或 PP6 的初始化计入该图。不把并行实验中的耗时当作单卡延迟基准。

| `--method` | 有效输入及用途 | 是否调用 PP6 |
|---|---|---|
| `guided` | 英文印刷段落，首稿固定前文，主方法 | 否 |
| `sequential` | 每次改字后用新前文打分 | 否 |
| `path` / `ink` / `strokes` | 只按字母路径、整词墨色或笔画残差复核 | 否 |
| `pool` / `lm` / `bonus` / `local` | 候选全收、按原图分差、原图固定奖励、只看遮挡反差 | 否 |
| `no_mask` / `distant` | 去掉遮挡项或换成异地遮挡项。仍按相同批次计算三个视图 | 否 |
| `double_strict` | 先执行 `guided`，再检查是否漏了重复字母 | 否 |
| `lines_protect` | 同一个 VLM 读整段及逐行稿，按字形保护原稿 | 否 |
| `pp6_protect` / `pp6_local` | 用 PP6 逐行稿，后者在整页不符合替换范围时再逐词复核 | 是 |
| `hanzi_guided` | 中文横排等距无标点单行，按字格提议并打分 | 否 |
| `hanzi_vote` | 同样的中文行，字库与 PP6 一致才改 VLM | 是 |

英文默认依次使用 Times New Roman、Latin Modern Roman、Arial、Georgia，中文依次使用微软雅黑、黑体、宋体。非本机路径可传 `--fonts` 后跟四个路径或 `--hanzi-fonts` 后跟三个路径。换用别的字体可以读自己的图，复算原表时要保留相同的文件摘要和顺序。英文定位面向至少五个词的排印段落，改字词一般为 4 至 22 个字母，可含允许的尾标点。中文程序针对给出的行图设计，未包含竖排、手写或多栏切分。

`--extra-font` 可多次使用，按顺序在四款英文字体之后添加本地字体。英文字符路径方法能估出排版时，`template_font` 列出实际选中的模板名。最后两次调用展示了追加一款已知字体的事后对照。模型相同，模板从 `arial.ttf` 变为 `bahnschrift.ttf`，第一句从 `I stilt remember that day.` 恢复为 `I still remember that day.`。默认四字体保持不变。

## 环境与验收

沿用[仓库环境与基础模型](../EVIDENCE_RUNS.md#运行条件)。实验使用单张 RTX 5070 Ti、离线模型、冻结权重。主方法用 `configs/server.yaml`、种子 20261224、bfloat16、SDPA、文字上限 512、贪心解码。PP6 用 CPU。各模型和预处理器的详细摘要位于本地 `reads/<模型>/native/settings.json` 和 `pp6/settings.json`。

| 模型 | 实际权重 SHA-256 或版本 |
|---|---|
| PaddleOCR-VL-1.8 | `f81de9c1db9fa5efcc0e7b330ae139303293706c071bbaeea2b0e8cd21c66b61` |
| PaddleOCR-VL-1.6 | `85a479d506a11e724e7285d395c551be69f41dbc16b6342d3cacfb189aed71db` |
| PP-OCRv6 medium | `024cad6a831de75c2c3c26e711ba8c4a82ccd24b`，加载前核验本地文件 |

按[四阶段验收](../EVIDENCE_RUNS.md#先做四阶段验收)依次使用 ToyAdapter、1.6 和 1.8，先看行为转录、排除记录，再逐项跑 exp1 至 exp4。为保留已有输出，本轮展开三个 YAML，仅改输出根目录，保存为 `runs/classical/{toy,smoke,smoke18}.yaml`。每行的行为和四阶段均已完成。

| 配置 | 清晰图整图正确 | 可用四元组 | exp2 替换行 | exp3 单头行 | exp4 路径行 |
|---|---:|---:|---:|---:|---:|
| ToyAdapter，`glyph-v1`，CPU float32 | 48/72 | 12/12 | 2,064 | 768 | 576 |
| Paddle 1.6，eager bfloat16 | 72/72 | 10/12 | 6,384 | 3,072 | 384 |
| Paddle 1.8，eager bfloat16 | 72/72 | 10/12 | 6,384 | 3,072 | 576 |

验收种子 20261223。两款 Paddle 都因 `query_or_grid_mismatch` 排除了 q00000 和 q00011，机制阶段各选六组。基础验收不用于证明字形方法的效果。本轮没有跑 `configs/full.yaml`、服务器保留集或 Ovis 的新方法。

## 复算新材料

命令使用 Bash 数组。已缓存的结果以图像、转录、代码和设置摘要校验。修改规则后应另选输出目录，避免与原记录混用。生成的图、激活与逐图结果全部留在本机。主试验和三项追加验证的静态摘要保存在 `configs/datasets/classical_*.lock.json` 与 `hanzi_lines.lock.json`。

```bash
set -e
fonts=(/mnt/c/Windows/Fonts/times.ttf "$HOME/.TinyTeX/texmf-dist/fonts/opentype/public/lm/lmroman10-regular.otf" /mnt/c/Windows/Fonts/arial.ttf /mnt/c/Windows/Fonts/georgia.ttf)
models=(paddle18 paddle16)
python scripts/build_classical_pairs.py
python scripts/build_hanzi_lines.py
python scripts/build_classical_flow.py
python scripts/build_classical_insert.py
python scripts/classical_pp6.py --splits pilot transfer flow insert
python scripts/hanzi_read.py --reader template
python scripts/hanzi_read.py --reader pp6
for m in "${models[@]}"; do
  sets=(transfer flow insert)
  if [[ "$m" == paddle18 ]]; then sets+=(pilot); fi
  python scripts/classical_views.py --model "$m" --views native --splits "${sets[@]}" hanzi
  python scripts/hanzi_read.py --reader "$m"
  python scripts/classical_evidence.py --jobs 6 --fonts "${fonts[@]}" --models "$m" --splits "${sets[@]}"
  python scripts/classical_reference.py --jobs 5 --fonts "${fonts[@]:0:2}" --model "$m" --splits "${sets[@]}"
  python scripts/classical_branches.py --model "$m" --splits "${sets[@]}"
  python scripts/classical_lines.py --model "$m" --splits transfer flow
  python scripts/classical_context.py --model "$m"
  python scripts/classical_continue.py --model "$m" --splits transfer
done
python scripts/classical_continue.py --model paddle18 --splits pilot
python scripts/hanzi_audit.py
python scripts/classical_audit.py --splits pilot --out "$base/early"
for s in transfer flow insert; do
  python scripts/classical_audit.py --splits "$s" --models "${models[@]}" --out "$base/$s-scores"
done
for s in transfer flow; do
  python scripts/classical_vote.py --fonts "${fonts[@]}" --splits "$s" --out "$base/$s-vote" --lines
done
python scripts/classical_local.py --fonts "${fonts[@]}" --splits flow --out "$base/flow-local"
python scripts/classical_paths.py
python scripts/classical_diagnostics.py --include continue vote isolated
python scripts/classical_doubles.py --fonts "${fonts[@]}" --splits insert --out "$base/insert-doubles"
```

以下两组在看过补字材料的误改后才追加，只改变字库，用于区分错配字体产生的候选和模型复核通过的候选。对相同图片、首稿、词框和新旧拼写，直接复用已有的分支分数。分支不同则重新运行模型。

```bash
for extra in tahoma bahnschrift; do
  python scripts/classical_evidence.py --fonts "${fonts[@]}" "/mnt/c/Windows/Fonts/$extra.ttf" --models "${models[@]}" --splits insert --jobs 6 --folder "font-$extra"
  for m in "${models[@]}"; do
    python scripts/classical_branches.py --model "$m" --strips "font-$extra" --splits insert
  done
done
python scripts/classical_fonts.py
```

## 复算历史材料和总表

历史对照以本机 `runs/evidence/final-audit` 和 `runs/evidence/text-readers` 为输入。缺失时按[历史复算入口](../EVIDENCE_RUNS.md)先生成。比对带摘要的历史原稿和图像，拒绝混用不对应的 PP6 行读数。1.8 五种输入均从原图重跑，原始输入与历史转录 440/440 一致。1.6 在旧段落上复用带摘要的原稿，只重跑新候选和打分。1.8 的旧两字体方法也从同一首稿重跑，逐页与之前的结果比较。

```bash
for kind in baseline checked; do
  python scripts/classical_evidence.py --fonts "${fonts[@]}" --models "${models[@]}" --splits lock dev --source "$kind" --jobs 6
  for m in "${models[@]}"; do
    python scripts/classical_branches.py --model "$m" --splits lock dev --source "$kind"
  done
done
python scripts/classical_reference.py --model paddle18 --fonts "${fonts[@]:0:2}" --splits lock dev --jobs 5
python scripts/classical_views.py --model paddle18 --splits lock dev
python scripts/classical_audit.py --splits pilot lock dev --out "$base/early"
python scripts/classical_audit.py --models "${models[@]}" --splits lock dev --out "$base/mini-scores"
python scripts/classical_audit.py --models "${models[@]}" --splits lock dev --out "$base/checked-scores" --checked
python scripts/classical_audit.py --models paddle18 --splits lock dev --out "$base/input-scores" --views
for m in "${models[@]}"; do
  python scripts/classical_continue.py --model "$m" --splits lock dev
done
python scripts/classical_vote.py --fonts "${fonts[@]}" --splits lock dev --out "$base/mini-vote"
python scripts/classical_local.py --fonts "${fonts[@]}" --splits transfer lock dev --out "$base/mini-local"
python scripts/classical_doubles.py --fonts "${fonts[@]}"
python scripts/classical_metrics.py
python scripts/report_classical.py
for f in "$base"/tables/classical-*.csv; do
  cmp "$f" "docs/records/evidence/$(basename "$f")"
done
python -m pytest -q
```

交互报告生成在 `runs/classical/results.html`。它将八张合成图、对照转录和汇总直接嵌入本地页面，无网络请求。可点击“显示全部对照”查看消融结果。发布表只包含汇总。`scripts/report_classical.py` 在合并前检查同模型、同材料、同方法的重复计数是否一致。

## 核对字段

- `runs/classical/accuracy.html` 可切换测试材料、模型与指标。每格代表一张非调试合成图，按整张是否一字不差分四类，图例与方格均可点击。共 1,488 张合成图。历史正文只嵌入汇总。
- `scripts/classical_metrics.py` 用 RapidFuzz 对参考文本到转录文本做最短编辑对齐。`classical-ocr.csv` 的 `replace`、`delete`、`insert` 是替换、漏读与多读，一条最短路径上的操作分类可能随实现而异。`cer`、`wer`、`ned`、`char_acc`、`exact_rate` 均保存为比例。中文未分词的 WER 留空。`classical-benchmarks.csv` 中 `delta` 为新分数减原分数。复算使用 `runs/tri_audit/dataset_scores` 内的固定版本预处理脚本，核对原读、原 PP6 联合与原联合加旧字形三组历史分数。

- `classical-fonts.csv` 按排印字体 `face` 和模板组合 `bank` 统计。`proposed` 是候选总数，单独放回原稿会变好的有 `helpful` 个，会变差的有 `harmful` 个。`lt` 仅计小写 l 换 t 的提议，`lt_harmful` 与 `lt_accepted` 分别计其中会增加错误和被采纳的次数。`arial`、`fifth` 是自动选中 Arial 和额外模板的页数。`before` 和 `errors` 分别为原读和复核的全文编辑数。

- `classical-english.csv` 含 `pilot` 与 `transfer`，主结果筛选 `split=transfer` 和 `subset=printed`。`classical-flow.csv`、`classical-insert.csv` 也用 `printed` 表示全体。`classical-hanzi.csv` 的全部行是 `subset=all`。`classical-paragraphs.csv` 包括 `chaos_bench_block` 和 `controls`。多个子集交叉，不应相加。
- `errors` 是合并连续空白后的编辑总数，`cer` 为错误除以真值总字符数。`exact` 按全文零错误计数。`changed` 按未合并空白的原字符串判断，与错误数变化不同。`improved` 与 `worse` 统计相对原读编辑数减少和增加的页。`fixed` 和 `spoiled` 专指从错到全对和从全对到错。当 PP6 为对照时，`spoiled` 也是相对该行所列 VLM 原读计算的。
- `classical-positions.csv` 中的 192 组是按词对、字体、颜色拆分的位置试验。`crossed` 要求 OX 和 XO 两张图的两处都读对，`all_four` 再加 OO 和 XX。`classical-primary.csv` 才是以 48 个独立词对作为单位的预定统计表。`saved` 为对照减主方法的错误数，正数有利于主方法，`low` 与 `high` 是 CER 差值的比例，乘 100 才是百分点。
- `classical-candidates.csv` 将每个候选单独放回未改的首稿，看全文编辑数变化。`classical-omissions.csv` 只看异常词位置原本读错的例子。`classical-paths.csv` 记录同一文本重新编码和保留生成路径的差别。`classical-eligibility.csv` 是两稿一致、可直接复核与回退的页数，空计数字段表示该类没有观测到。`classical-doubles.csv` 比较补字前后的变化，参照物是 `guided`，其余主表的参照物均为 VLM 原读。


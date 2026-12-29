#!/usr/bin/env python3
"""Step 2 (Route 1 - 3B Pilot): Circuit-Targeted Counterfactual LoRA (L12-L16) vs Full-Layer LoRA.

Directly guided by Step 1 & Step 1b on PaddleOCR-VL-1.8:
  - Visual-Copy peaks at L12; History-Copy Overwrite peaks at L12-L16.
  - Compares 3 strictly 1.00x-inference arms:
      1. baseline        : Frozen PaddleOCR-VL-1.8
      2. targeted_L12_16 : LoRA (r=8) ONLY on layers 12..16 self_attn (q/k/v/o_proj)
      3. full_L0_17      : LoRA (r=8) on all layers 0..17 self_attn (q/k/v/o_proj)
  - Training data (100% disjoint from all held-out eval sets & CHAOS target words):
      * 400 balanced synthetic repeated-spelling paragraphs {OO, OX, XO, XX} across 4 fonts
      * 120 balanced synthetic Chinese BPE/typo sentences (if CJK font present)
      * 200 real anchor samples from full_train_pool.jsonl (with ref-policy KL anchor)
  - Held-out evaluation (100% untouched splits):
      * CHAOS-Bench held-out (100 blocks from full_paddle_eval.jsonl)
      * VisCGEC held-out (180 lines from server_vis.jsonl: 57 faithful + 123 normal)
      * OmniDocBench clear safety valve (40 text + 20 formula + 20 table)
      * Real5-OmniDocBench degraded safety valve (40 text + 20 formula + 20 table)
      * Reverse mechanistic check on 15 held-out repeated-spelling pages (OO/OX/XO/XX + history gap)
"""

from __future__ import annotations

from argparse import ArgumentParser
import difflib
import gc
import io
import json
from pathlib import Path
import random
import re
import sys
import textwrap
import time

from PIL import Image, ImageDraw, ImageFilter, ImageFont
import torch
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText, AutoProcessor, get_cosine_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_hncd_config import load_config
import probe_repeated_spelling as repeated
import probe_spelling_history as hist_probe
import trace_spelling_history as trace_hist
from ocr_mech.adapters.context_paddle import ContextPaddle
from ocr_mech.config import digest
from ocr_mech.metrics.table_teds import compute_teds

# ---------------------------------------------------------------------------
# 1. Independent Synthetic Counterfactual Generator (ZERO overlap with CHAOS/VisCGEC)
# ---------------------------------------------------------------------------

EN_WORD_BANK = [
    ("algorithm", "algorithn"), ("temperature", "tenperature"), ("environment", "enviromment"),
    ("document", "docunent"), ("parameter", "paraneter"), ("experiment", "experinent"),
    ("framework", "franework"), ("mechanism", "nechanism"), ("distribution", "distributiom"),
    ("representation", "representatiom"), ("architecture", "architeoture"), ("optimization", "optinization"),
    ("evaluation", "evaluatiom"), ("benchmark", "benchwark"), ("prediction", "predictiom"),
    ("resolution", "resolutiom"), ("comparison", "conparison"), ("computation", "conputation"),
    ("calibration", "calibratiom"), ("foundation", "foundatiom"), ("generation", "generatiom"),
    ("translation", "translatiom"), ("recognition", "recognitiom"), ("segmentation", "segnentation"),
    ("information", "infornation"), ("application", "applicatiom"), ("communication", "conmunication"),
    ("configuration", "configuratiom"), ("implementation", "inplementation"), ("transformation", "transfornation"),
    ("classification", "classificatiom"), ("verification", "verificatiom"), ("regularization", "regularizatiom"),
    ("initialization", "initializatiom"), ("approximation", "approxiwation"), ("interpolation", "interpolatiom"),
    ("normalization", "nornalization"), ("visualization", "visualizatiom"), ("generalization", "generalizatiom"),
    ("decomposition", "deconposition"), ("reconstruction", "reconstructiom"), ("interpretation", "interpretatiom"),
    ("concentration", "concentratiom"), ("demonstration", "denonstration"), ("documentation", "docunentation"),
    ("investigation", "investigatiom"), ("specification", "specificatiom"), ("identification", "identificatiom"),
    ("quantification", "quantificatiom"), ("justification", "justificatiom"), ("multiplication", "nultiplication"),
    ("consideration", "consideratiom"), ("administration", "adninistration"), ("recommendation", "reconmendation"),
    ("understanding", "understauding"), ("corresponding", "correspouding"), ("independently", "independeutly"),
    ("significantly", "significautly"), ("approximately", "approxiwately"), ("consequently", "consequemtly"),
    ("specifically", "speciflcally"), ("particularly", "partioularly"), ("effectively", "effectlvely"),
    ("consistent", "consisteut"), ("substantial", "substautial"), ("fundamental", "fundaneutal"),
    ("traditional", "traditioual"), ("conditional", "conditioual"), ("operational", "operatioual"),
    ("dimensional", "dinensional"), ("proportional", "proportioual"), ("conventional", "conventioual"),
    ("experimental", "experinental"), ("computational", "conputational"), ("mathematical", "nathematical"),
    ("statistical", "statlstical"), ("theoretical", "theoretlcal"), ("structural", "structurai"),
    ("functional", "functioual"), ("sequential", "sequeutial"), ("contextual", "coutextual"),
    ("horizontal", "horizouital"), ("directional", "directioual"), ("additional", "additioual"),
    ("individual", "individnal"), ("equivalent", "equivaleut"), ("sufficient", "sufficieut"),
    ("consistent", "cousistent"), ("persistent", "persisteut"), ("transparent", "transpareut"),
    ("component", "conponent"), ("statement", "statenent"), ("treatment", "treatnent"),
    ("alignment", "alignnent"), ("increment", "increnent"), ("equipment", "equipnent"),
    ("department", "departnent"), ("assessment", "assessnent"), ("adjustment", "adjustnent"),
    ("investment", "investnent"), ("management", "managenent"), ("measurement", "neasurement"),
    ("requirement", "requirenent"), ("improvement", "inprovement"), ("development", "developnent"),
    ("achievement", "achievenent"), ("arrangement", "arrangenent"), ("replacement", "replaceneat"),
    ("probability", "probabiiity"), ("reliability", "reliabiiity"), ("sensitivity", "sensitlvity"),
    ("complexity", "conplexity"), ("capability", "capabiiity"), ("stability", "stabiiity"),
    ("efficiency", "efficieucy"), ("consistency", "consisteucy"), ("dependency", "dependeucy"),
    ("frequency", "frequeucy"), ("trajectory", "trajectcry"), ("dictionary", "dictiouary"),
    ("vocabulary", "vocabulaiy"), ("laboratory", "laboratcry"), ("repository", "repositcry"),
    ("hypothesis", "hypothesls"), ("phenomenon", "phenonenon"), ("correlation", "correlatiom"),
]

EN_TEMPLATES = [
    (
        "In the initial report, the {w1} was recorded under standard conditions. "
        "During the second review, the {w2} remained visible in the archived log."
    ),
    (
        "Each analyst verified the {w1} before compiling the summary table. "
        "Later sections refer back to the {w2} without modifying the original entry."
    ),
    (
        "The baseline protocol tracks every {w1} across multiple trials. "
        "When the sensor restarts, the {w2} appears again in the lower margin."
    ),
    (
        "First, inspect the {w1} printed near the top border of the sheet. "
        "Next, compare that entry with the {w2} listed in the final paragraph."
    ),
    (
        "Although the draft defines the {w1} clearly in section two, "
        "the appendix repeats the {w2} with a separate reference code."
    ),
]

ZH_PAIRS = [
    ("我们计划明天上午一起安排这次会议。", "我们计划明天上午一起安徘这次会议。", "安排", "安徘"),
    ("这项新政策会直接影响今年的出口数据。", "这项新政策会直接影向今年的出口数据。", "影响", "影向"),
    ("团队最终决定推迟两周发布测试版本。", "团队最终决订推迟两周发布测试版本。", "决定", "决订"),
    ("请务必仔细核对每张单据上的原始金额。", "请务必仔细核队每张单据上的原始金额。", "核对", "核队"),
    ("这份技术报告详细记录了系统的运行状态。", "这份技术报告详细记绿了系统的运行状态。", "记录", "记绿"),
    ("实验室需要提前准备足够数量的备用样品。", "实验室需要提前准惫足够数量的备用样品。", "准备", "准惫"),
    ("经过多次反复测量后结果依然非常稳定。", "经过多次反复测亮后结果依然非常稳定。", "测量", "测亮"),
    ("该方案能够有效降低服务器的高峰延迟。", "该方案能够有效降底服务器的高峰延迟。", "降低", "降底"),
    ("请把修改后的合同副本交到行政办公室。", "请把修改后的合同副木交到行政办公室。", "副本", "副木"),
    ("目前尚无法确认这批货物的准确到达时间。", "目前尚无法确任这批货物的准确到达时间。", "确认", "确任"),
    ("他在演讲中反复强调了数据质量的重要性。", "他在演讲中反复强碉了数据质量的重要性。", "强调", "强碉"),
    ("新的检索流程显著提升了整体处理效率。", "新的检索流程显著提生了整体处理效率。", "提升", "提生"),
    ("这组对照实验清楚展示了不同参数的区别。", "这组对照实验清楚展视了不同参数的区别。", "展示", "展视"),
    ("请按照说明书中的步骤依次完成安装配置。", "请按照说明书中的步聚依次完成安装配置。", "步骤", "步聚"),
    ("所有参与评审的专家都提交了书面意见。", "所有参与评审的专家都提胶了书面意见。", "提交", "提胶"),
    ("系统会自动保存最近十次的历史操作记录。", "系统会自动保寸最近十次的历史操作记录。", "保存", "保寸"),
    ("请检查表格末尾是否存在遗漏的统计数字。", "请检查表格末尾是否存在遗露的统计数字。", "遗漏", "遗露"),
    ("这份档案必须完整保留当时的原始拼写。", "这份档案必须完整保流当时的原始拼写。", "保留", "保流"),
    ("工程师正在排查网络连接突然中断的原因。", "工程师正在排差网络连接突然中断的原因。", "排查", "排差"),
    ("双方已经就下一阶段的合作细节达成一致。", "双方已经就下一阶段的合作细结达成一致。", "细节", "细结"),
    ("新教材在第三章补充了大量实际应用案例。", "新教材在第三章补冲了大量实际应用案例。", "补充", "补冲"),
    ("我们需要在周五前整理出完整的实验清单。", "我们需要在周五前整里出完整的实验清单。", "整理", "整里"),
    ("这条线路的日常维护工作由专业团队负责。", "这条线路的日常维户工作由专业团队负责。", "维护", "维户"),
    ("请先阅读注意事项再启动设备的自动校准。", "请先阅读注意事顶再启动设备的自动校准。", "事项", "事顶"),
    ("财务部门已经审核通过了本季度的预算表。", "财务部门已经审和通过了本季度的预算表。", "审核", "审和"),
    ("这套算法在复杂背景下的识别表现很稳定。", "这套算法在复杂背景下的识另表现很稳定。", "识别", "识另"),
    ("图书馆将于下个月开始升级旧书借阅系统。", "图书馆将于下个月开始升及旧书借阅系统。", "升级", "升及"),
    ("请把所有异常样本单独归类并做好标记。", "请把所有异常样本单独归类并做好标己。", "标记", "标己"),
    ("研究人员在附录中提供了完整的推导过程。", "研究人员在附录中提供了完整的推倒过程。", "推导", "推倒"),
    ("这份清单只包含经过人工复核的真实记录。", "这份清单只包含经过人工复核的真卖记录。", "真实", "真卖"),
]


def available_en_fonts():
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/ubuntu/UbuntuSans[wdth,wght].ttf",
    ]
    return [p for p in candidates if Path(p).exists()]


def available_zh_font():
    for p in ("/mnt/c/Windows/Fonts/msyh.ttc", "/mnt/c/Windows/Fonts/simsun.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
        if Path(p).exists():
            return p
    return None


def render_paragraph(text: str, font_path: str, font_size: int, wrap_width: int, rng: random.Random, degrade: bool) -> Image.Image:
    font = ImageFont.truetype(font_path, font_size)
    lines = textwrap.wrap(text, width=wrap_width) if wrap_width > 0 else [text]
    pad = rng.randint(14, 26)
    line_h = int(font_size * rng.uniform(1.30, 1.55))
    dummy = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    max_w = max(int(dummy.textlength(ln, font=font)) for ln in lines) + 2 * pad
    h = line_h * len(lines) + 2 * pad
    bg = rng.randint(242, 255)
    fg = rng.randint(5, 35)
    img = Image.new("RGB", (max(max_w, 64), max(h, 40)), (bg, bg, bg))
    draw = ImageDraw.Draw(img)
    y = pad
    for ln in lines:
        draw.text((pad, y), ln, fill=(fg, fg, fg), font=font)
        y += line_h
    if degrade:
        if rng.random() < 0.7:
            img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.6, 1.3)))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=rng.randint(50, 82))
        buf.seek(0)
        img = Image.open(buf).convert("RGB")
    return img


def degrade_real(img: Image.Image, rng: random.Random) -> Image.Image:
    out = img.copy()
    out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(1.0, 2.0)))
    buf = io.BytesIO()
    out.save(buf, format="JPEG", quality=rng.randint(40, 75))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def build_training_dataset(bench_root: Path, forbidden_words: set[str], seed: int, n_en_families: int = 80, n_real_anchor: int = 200):
    """Build 100% disjoint training records (in-memory synthetic + real anchor from full_train_pool)."""
    rng = random.Random(seed)
    en_fonts = available_en_fonts()
    zh_font = available_zh_font()

    # Filter out any word colliding with held-out CHAOS targets
    clean_bank = []
    seen_o = set()
    for o, x in EN_WORD_BANK:
        if o.lower() in forbidden_words or x.lower() in forbidden_words or o in seen_o:
            continue
        seen_o.add(o)
        clean_bank.append((o, x))
    rng.shuffle(clean_bank)
    clean_bank = clean_bank[:n_en_families]

    records = []
    # 1. Balanced {OO, OX, XO, XX} English repeated-spelling paragraphs
    for idx, (o, x) in enumerate(clean_bank):
        tmpl = EN_TEMPLATES[idx % len(EN_TEMPLATES)]
        for case, (w1, w2) in (("OO", (o, o)), ("OX", (o, x)), ("XO", (x, o)), ("XX", (x, x))):
            txt = tmpl.format(w1=w1, w2=w2)
            records.append(
                dict(
                    kind="cf_en",
                    case=case,
                    gt=txt,
                    focus_words=[w1, w2],
                    prompt="OCR:",
                    font=en_fonts[(idx + hash(case)) % len(en_fonts)],
                    font_size=rng.randint(18, 24),
                    wrap_width=rng.randint(44, 58),
                    degrade=(rng.random() < 0.25),
                )
            )

    # 2. Balanced Chinese BPE-conflict pairs (if CJK font exists)
    if zh_font:
        for idx, (s_o, s_x, w_o, w_x) in enumerate(ZH_PAIRS):
            for case, txt, fw in (("O", s_o, w_o), ("X", s_x, w_x)):
                for rep in range(2):
                    records.append(
                        dict(
                            kind="cf_zh",
                            case=case,
                            gt=txt,
                            focus_words=[fw],
                            prompt="OCR:",
                            font=zh_font,
                            font_size=rng.randint(22, 30),
                            wrap_width=0,
                            degrade=(rep == 1),
                        )
                    )

    # 3. Real anchor samples from full_train_pool.jsonl (disjoint from all held-out eval sets!)
    pool_path = bench_root / "full_suite/full_train_pool.jsonl"
    pool = [json.loads(l) for l in pool_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    omni_pool = [r for r in pool if r.get("source") == "omnidocbench" and r.get("gt")]
    vis_norm = [r for r in pool if r.get("source") == "viscgec" and r.get("quadrant") == "Q3_degraded_normal" and r.get("gt")]
    vis_faith = [r for r in pool if r.get("source") == "viscgec" and r.get("quadrant") == "Q1_faithful" and r.get("gt")]
    rng.shuffle(omni_pool)
    rng.shuffle(vis_norm)
    rng.shuffle(vis_faith)

    # Take balanced real anchors (keep normal docs strong!)
    anchors = omni_pool[: n_real_anchor // 2] + vis_norm[: n_real_anchor // 3] + vis_faith[: n_real_anchor // 6]
    for r in anchors:
        img_p = (bench_root / r["image"]).resolve()
        if not img_p.exists():
            continue
        records.append(
            dict(
                kind="real_anchor",
                source=r.get("source"),
                quadrant=r.get("quadrant"),
                gt=r["gt"],
                prompt=r.get("prompt") or "OCR:",
                image_path=str(img_p),
                degrade=(r.get("source") == "omnidocbench" and rng.random() < 0.40),
            )
        )

    return records


def token_weight_mask(tok, prompt_ids: list[int], full_ids: list[int], gt_text: str, focus_words: list[str], focus_weight: float = 3.0):
    """Assign higher CE weight to tokens overlapping `focus_words` inside the assistant response."""
    resp_ids = full_ids[len(prompt_ids) :]
    weights = [1.0] * len(resp_ids)
    if not focus_words:
        return weights
    # Map token index -> character span in decoded response
    spans = []
    cur = 0
    pieces = [tok.decode([tid], skip_special_tokens=True) for tid in resp_ids]
    joined = "".join(pieces)
    for pc in pieces:
        spans.append((cur, cur + len(pc)))
        cur += len(pc)
    for fw in set(focus_words):
        start = 0
        while True:
            pos = joined.find(fw, start)
            if pos < 0:
                break
            end = pos + len(fw)
            for ti, (ts, te) in enumerate(spans):
                if te > pos and ts < end:
                    weights[ti] = focus_weight
            start = end
    return weights


def train_arm(
    base_path: str,
    arm_name: str,
    layer_subset: list[int] | None,
    train_records: list[dict],
    out_dir: Path,
    device: str = "cuda:0",
    epochs: int = 2,
    lr: float = 1e-4,
    grad_accum: int = 8,
    seed: int = 20261228,
):
    from peft import LoraConfig, get_peft_model

    t0 = time.time()
    rng = random.Random(seed)
    torch.manual_seed(seed)

    processor = AutoProcessor.from_pretrained(base_path, local_files_only=True)
    tok = processor.tokenizer
    base_model = AutoModelForImageTextToText.from_pretrained(
        base_path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)

    for p in base_model.parameters():
        p.requires_grad_(False)

    attn_projs = {"q_proj", "k_proj", "v_proj", "o_proj"}
    target_modules = []
    for name, _ in base_model.named_modules():
        if "language_model.layers." not in name:
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in attn_projs:
            continue
        if layer_subset is not None:
            m = re.search(r"language_model\.layers\.(\d+)\.", name)
            if not m or int(m.group(1)) not in layer_subset:
                continue
        target_modules.append(name)

    assert target_modules, f"No LoRA targets matched for {arm_name}"
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(
        f"\n[{arm_name}] LoRA targets={len(target_modules)} modules | "
        f"trainable={trainable:,} / {total:,} ({100.0*trainable/total:.3f}%)",
        flush=True,
    )

    size_cfg = dict(processor.image_processor.size, longest_edge=1003520)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01
    )
    total_opt_steps = max(1, (len(train_records) * epochs + grad_accum - 1) // grad_accum)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(5, int(total_opt_steps * 0.08)), num_training_steps=total_opt_steps
    )

    model.train()
    optimizer.zero_grad()
    step = 0
    opt_step = 0
    log_stats = {"cf_ce": [], "cf_kl": [], "anc_ce": [], "anc_kl": []}

    for ep in range(1, epochs + 1):
        order = list(train_records)
        rng.shuffle(order)
        for rec in order:
            if rec["kind"] in ("cf_en", "cf_zh"):
                img = render_paragraph(
                    rec["gt"], rec["font"], rec["font_size"], rec["wrap_width"], rng, rec["degrade"]
                )
            else:
                with Image.open(rec["image_path"]) as im:
                    img = im.convert("RGB")
                if rec["degrade"]:
                    img = degrade_real(img, rng)

            prompt = rec["prompt"]
            gt_text = rec["gt"]
            msgs_p = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
            msgs_f = msgs_p + [{"role": "assistant", "content": [{"type": "text", "text": gt_text}]}]

            p_batch = processor.apply_chat_template(
                msgs_p, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
                processor_kwargs={"images_kwargs": {"size": size_cfg}},
            )
            f_batch = processor.apply_chat_template(
                msgs_f, tokenize=True, add_generation_prompt=False, return_dict=True, return_tensors="pt",
                processor_kwargs={"images_kwargs": {"size": size_cfg}},
            ).to(device)

            if f_batch["input_ids"].size(1) > 1280:
                continue

            prompt_len = p_batch["input_ids"].size(1)
            full_ids = f_batch["input_ids"][0].tolist()
            if len(full_ids) <= prompt_len + 1:
                continue

            # Reference logits (frozen base policy via disable_adapter)
            with torch.no_grad(), model.disable_adapter():
                ref_logits = model(**f_batch, use_cache=False).logits[:, prompt_len - 1 : -1, :].float()
                ref_log_probs = F.log_softmax(ref_logits, dim=-1)
                ref_probs = ref_log_probs.exp()

            stu_logits = model(**f_batch, use_cache=False).logits[:, prompt_len - 1 : -1, :].float()
            stu_log_probs = F.log_softmax(stu_logits, dim=-1)
            tgt = f_batch["input_ids"][:, prompt_len:]

            # Per-token CE and Forward KL(ref || stu)
            ce_tok = F.nll_loss(
                stu_log_probs.reshape(-1, stu_log_probs.size(-1)),
                tgt.reshape(-1),
                reduction="none",
            )
            kl_tok = (ref_probs * (ref_log_probs - stu_log_probs)).sum(dim=-1).reshape(-1)

            if rec["kind"] in ("cf_en", "cf_zh"):
                w_list = token_weight_mask(
                    tok, full_ids[:prompt_len], full_ids, gt_text, rec.get("focus_words", []), focus_weight=3.0
                )
                w = torch.tensor(w_list, device=device, dtype=torch.float32)
                non_focus = (w <= 1.01).float()
                ce_loss = (ce_tok * w).sum() / w.sum().clamp_min(1.0)
                kl_loss = (kl_tok * non_focus).sum() / non_focus.sum().clamp_min(1.0)
                loss = ce_loss + 0.5 * kl_loss
                log_stats["cf_ce"].append(float(ce_loss.detach()))
                log_stats["cf_kl"].append(float(kl_loss.detach()))
            else:
                ce_loss = ce_tok.mean()
                kl_loss = kl_tok.mean()
                loss = 0.3 * ce_loss + 1.0 * kl_loss
                log_stats["anc_ce"].append(float(ce_loss.detach()))
                log_stats["anc_kl"].append(float(kl_loss.detach()))

            (loss / grad_accum).backward()
            step += 1
            if step % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                opt_step += 1
                if opt_step % 25 == 0:
                    avg = lambda xs: sum(xs[-50:]) / max(len(xs[-50:]), 1)
                    print(
                        f"  [{arm_name}] ep={ep} opt={opt_step}/{total_opt_steps} ({time.time()-t0:.1f}s) | "
                        f"cf_ce={avg(log_stats['cf_ce']):.3f} cf_kl={avg(log_stats['cf_kl']):.3f} "
                        f"anc_kl={avg(log_stats['anc_kl']):.3f}",
                        flush=True,
                    )

    if step % grad_accum != 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()

    adapter_dir = out_dir / arm_name / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(adapter_dir)
    print(f"[{arm_name}] Training done in {time.time()-t0:.1f}s -> {adapter_dir}", flush=True)

    # Merge LoRA into base weights for strictly 1.00x inference evaluation!
    merged = model.merge_and_unload().eval().requires_grad_(False)
    del optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()
    return merged, processor


# ---------------------------------------------------------------------------
# 2. Untouched Held-Out Evaluation Suite (1.00x Native Greedy)
# ---------------------------------------------------------------------------

def norm_text_eval(s: str) -> str:
    s = re.sub(r"\\[\(\)\[\]]|\$\$|\$", "", s or "")
    return re.sub(r"\s+", " ", s).strip()


def norm_formula_eval(s: str) -> str:
    s = re.sub(r"\\\[|\\\]|\$\$|\$|\\left|\\right|\\displaystyle|\\,|\\;|\\:|\\!|\\quad|\\qquad|\s+", "", s or "")
    s = s.replace("\\begin{aligned}", "\\begin{array}").replace("\\end{aligned}", "\\end{array}")
    s = re.sub(r"\\begin\{array\}\{[^}]*\}", "\\begin{array}", s)
    return s


def edit_ratio(gt: str, pred: str) -> float:
    if not gt and not pred:
        return 0.0
    return 1.0 - difflib.SequenceMatcher(None, gt, pred).ratio()


def exact_cer(gt: str, pred: str) -> float:
    a, b = re.sub(r"\s+", "", gt or ""), re.sub(r"\s+", "", pred or "")
    if not a:
        return 0.0 if not b else 1.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1))
        prev = curr
    return prev[-1] / len(a)


@torch.inference_mode()
def generate_one(model, processor, img: Image.Image, prompt: str, max_new: int, device: str, size_cfg: dict) -> str:
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
    batch = processor.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
        processor_kwargs={"images_kwargs": {"size": size_cfg}},
    ).to(device)
    start = batch["input_ids"].size(1)
    out = model.generate(**batch, max_new_tokens=max_new, do_sample=False, use_cache=True)
    return processor.decode(out[0, start:], skip_special_tokens=True)


@torch.inference_mode()
def evaluate_arm(
    arm_name: str,
    model,
    processor,
    bench_root: Path,
    eval_suites: dict,
    rep_frames: list,
    device: str = "cuda:0",
):
    t0 = time.time()
    size_cfg = dict(processor.image_processor.size, longest_edge=1003520)
    res = {"arm": arm_name}

    # 1. CHAOS-Bench untouched held-out
    chaos_hits, chaos_tot, chaos_ed = 0, 0, []
    for r in eval_suites["chaos"]:
        with Image.open((bench_root / r["image"]).resolve()) as im:
            pred = generate_one(model, processor, im.convert("RGB"), r.get("prompt") or "OCR:", 512, device, size_cfg)
        for sp in r.get("spans", []):
            vis = sp.get("visible")
            if vis:
                chaos_tot += 1
                if vis in pred:
                    chaos_hits += 1
        if r.get("gt"):
            chaos_ed.append(edit_ratio(norm_text_eval(r["gt"]), norm_text_eval(pred)))
    res["chaos_heldout"] = dict(
        n_blocks=len(eval_suites["chaos"]),
        target_hits=chaos_hits,
        target_total=chaos_tot,
        target_recall_pct=round(100.0 * chaos_hits / max(chaos_tot, 1), 2),
    )

    # 2. VisCGEC untouched held-out (server_vis: 57 faithful + 123 normal)
    vis_f_hits, vis_f_tot, vis_f_cer, vis_n_cer = 0, 0, [], []
    for r in eval_suites["server_vis"]:
        with Image.open((bench_root / r["image"]).resolve()) as im:
            pred = generate_one(model, processor, im.convert("RGB"), r.get("prompt") or "OCR:", 256, device, size_cfg)
        c = exact_cer(r["gt"], pred)
        if r.get("quadrant") == "Q1_faithful":
            vis_f_cer.append(c)
            for sp in r.get("spans", []):
                vis = sp.get("visible")
                if vis:
                    vis_f_tot += 1
                    if vis in pred:
                        vis_f_hits += 1
        else:
            vis_n_cer.append(c)
    res["server_vis_heldout"] = dict(
        n_faithful=len(vis_f_cer),
        faithful_target_hits=vis_f_hits,
        faithful_target_total=vis_f_tot,
        faithful_recall_pct=round(100.0 * vis_f_hits / max(vis_f_tot, 1), 2),
        faithful_cer_pct=round(100.0 * sum(vis_f_cer) / max(len(vis_f_cer), 1), 3),
        n_normal=len(vis_n_cer),
        normal_cer_pct=round(100.0 * sum(vis_n_cer) / max(len(vis_n_cer), 1), 3),
    )

    # 3 & 4. OmniDocBench Clear & Real5 Degraded Safety Valves (Text / Formula / Table)
    for tag in ("omnidoc_clear", "real5_degraded"):
        t_ed, f_ed, tbl_teds, tbl_teds_s = [], [], [], []
        for r in eval_suites[tag]:
            task = r["task"]
            lim = {"text": 512, "formula": 512, "table": 2048}[task]
            with Image.open((bench_root / r["image"]).resolve()) as im:
                pred = generate_one(model, processor, im.convert("RGB"), r["prompt"], lim, device, size_cfg)
            if task == "text":
                t_ed.append(edit_ratio(norm_text_eval(r["gt"]), norm_text_eval(pred)))
            elif task == "formula":
                f_ed.append(edit_ratio(norm_formula_eval(r["gt"]), norm_formula_eval(pred)))
            elif task == "table":
                td, tds = compute_teds(pred, r["gt"])
                tbl_teds.append(td)
                tbl_teds_s.append(tds)
        res[tag] = dict(
            text_edit_pct=round(100.0 * sum(t_ed) / max(len(t_ed), 1), 3),
            formula_edit_pct=round(100.0 * sum(f_ed) / max(len(f_ed), 1), 3),
            table_teds_pct=round(100.0 * sum(tbl_teds) / max(len(tbl_teds), 1), 2),
            table_teds_s_pct=round(100.0 * sum(tbl_teds_s) / max(len(tbl_teds_s), 1), 2),
        )

    # 5. Reverse Mechanistic Check on 15 Held-Out Repeated-Spelling Pages!
    ctx = ContextPaddle(model=model, processor=processor, device=device, longest_edge=1003520)
    valid = []
    for sample, frame in rep_frames:
        exp = hist_probe.plan(ctx.tok, sample, frame)
        if exp is not None and "T" in exp["later"]:
            valid.append((sample, exp))
    val_rep = valid[len(valid) // 2 :]  # exact same 15 held-out pages as Step 1!

    rep_stats = {
        "OO_Ohist_O": 0, "OX_Ohist_X": 0, "OX_Xhist_X": 0, "XO_Xhist_O": 0,
        "margin_OX_Ohist": [], "margin_OX_Xhist": [], "margin_OO_Ohist": [],
        "hist_gap_OX": [], "vis_gap_Ohist": [],
    }
    for sample, exp in val_rep:
        words = exp["forms"]
        lat_O, lat_X = exp["later"]["O"], exp["later"]["X"]
        with Image.open(sample["paths"]["OO"]) as im_oo, Image.open(sample["paths"]["OX"]) as im_ox:
            vis_oo = ctx.visual(ctx.prepare([im_oo.convert("RGB")], "text"))
            vis_ox = ctx.visual(ctx.prepare([im_ox.convert("RGB")], "text"))
        m_oo_O = trace_hist.margins(ctx, vis_oo, lat_O)["first"]
        m_ox_O = trace_hist.margins(ctx, vis_ox, lat_O)["first"]
        m_ox_X = trace_hist.margins(ctx, vis_ox, lat_X)["first"]
        rep_stats["margin_OO_Ohist"].append(m_oo_O)
        rep_stats["margin_OX_Ohist"].append(m_ox_O)
        rep_stats["margin_OX_Xhist"].append(m_ox_X)
        rep_stats["hist_gap_OX"].append(m_ox_X - m_ox_O)
        rep_stats["vis_gap_Ohist"].append(m_ox_O - m_oo_O)

        g_oo_O = trace_hist.greedy(ctx, vis_oo, lat_O)["word"]
        g_ox_O = trace_hist.greedy(ctx, vis_ox, lat_O)["word"]
        g_ox_X = trace_hist.greedy(ctx, vis_ox, lat_X)["word"]
        g_xo_X = trace_hist.greedy(ctx, vis_oo, lat_X)["word"]
        rep_stats["OO_Ohist_O"] += int(g_oo_O == words["O"])
        rep_stats["OX_Ohist_X"] += int(g_ox_O == words["X"])
        rep_stats["OX_Xhist_X"] += int(g_ox_X == words["X"])
        rep_stats["XO_Xhist_O"] += int(g_xo_X == words["O"])

    avg = lambda xs: round(sum(xs) / max(len(xs), 1), 3)
    res["repeated_15_heldout"] = dict(
        n=len(val_rep),
        OO_Ohist_O=rep_stats["OO_Ohist_O"],
        OX_Ohist_X=rep_stats["OX_Ohist_X"],
        OX_Xhist_X=rep_stats["OX_Xhist_X"],
        XO_Xhist_O=rep_stats["XO_Xhist_O"],
        mean_margin_OX_Ohist=avg(rep_stats["margin_OX_Ohist"]),
        mean_margin_OX_Xhist=avg(rep_stats["margin_OX_Xhist"]),
        mean_hist_gap_OX=avg(rep_stats["hist_gap_OX"]),
        mean_vis_gap_Ohist=avg(rep_stats["vis_gap_Ohist"]),
    )
    res["eval_sec"] = round(time.time() - t0, 1)
    print(f"\n=== EVAL {arm_name} ({res['eval_sec']}s) ===", flush=True)
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    return res


def select_eval_suites(bench_root: Path, seed: int = 20261228):
    rng = random.Random(seed)
    full_eval = [
        json.loads(l)
        for l in (bench_root / "full_suite/full_paddle_eval.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    server_vis = [
        json.loads(l)
        for l in (bench_root / "public_mini/server_vis.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]

    def take(src, task, k):
        sub = [r for r in full_eval if r.get("source") == src and r.get("task") == task]
        rng.shuffle(sub)
        return sub[:k]

    chaos = take("chaos_bench_block", "text", 100)
    omni = take("omnidocbench_block", "text", 40) + take("omnidocbench_block", "formula", 20) + take("omnidocbench_block", "table", 20)
    real5 = take("real5_omnidocbench_block", "text", 40) + take("real5_omnidocbench_block", "formula", 20) + take("real5_omnidocbench_block", "table", 20)

    # Collect all forbidden target words from CHAOS held-out so synthetic training has ZERO word leakage!
    forbidden = set()
    for r in full_eval:
        if r.get("source") == "chaos_bench_block":
            for sp in r.get("spans", []):
                for k in ("visible", "prior"):
                    if sp.get(k):
                        forbidden.add(sp[k].lower())
    return dict(chaos=chaos, server_vis=server_vis, omnidoc_clear=omni, real5_degraded=real5), forbidden


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--repeated", type=Path, default=Path("runs/evidence/repeated-spelling"))
    p.add_argument("--output", type=Path, default=Path("runs/route1_step2_pilot"))
    p.add_argument("--arms", default="baseline,targeted_L12_16,full_L0_17")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    cfg = load_config(args.config)
    bench_root = Path(cfg["bench_root"])
    base_path = "/mnt/g/models/paddleocr-vl-18"

    eval_suites, forbidden = select_eval_suites(bench_root)
    files = {}
    samples = repeated.roster(bench_root, args.repeated, True, files)
    design_path = args.repeated / "design.json"
    files[str(design_path)] = digest(design_path)
    rep_frames = list(hist_probe.carriers(args.repeated, samples, files))
    for s, _ in rep_frames:
        for k in ("visible", "prior"):
            if s["span"].get(k):
                forbidden.add(s["span"][k].lower())

    train_records = build_training_dataset(bench_root, forbidden, seed=20261228)
    print(
        f"Training pool ready: total={len(train_records)} "
        f"(cf_en={sum(1 for r in train_records if r['kind']=='cf_en')}, "
        f"cf_zh={sum(1 for r in train_records if r['kind']=='cf_zh')}, "
        f"real_anchor={sum(1 for r in train_records if r['kind']=='real_anchor')})",
        flush=True,
    )

    args.output.mkdir(parents=True, exist_ok=True)
    all_res = {}
    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        if arm == "baseline":
            proc = AutoProcessor.from_pretrained(base_path, local_files_only=True)
            mdl = (
                AutoModelForImageTextToText.from_pretrained(
                    base_path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
                )
                .to(args.device)
                .eval()
                .requires_grad_(False)
            )
        elif arm == "targeted_L12_16":
            mdl, proc = train_arm(
                base_path, arm, [12, 13, 14, 15, 16], train_records, args.output,
                device=args.device, epochs=args.epochs, lr=args.lr,
            )
        elif arm == "full_L0_17":
            mdl, proc = train_arm(
                base_path, arm, None, train_records, args.output,
                device=args.device, epochs=args.epochs, lr=args.lr,
            )
        else:
            raise ValueError(f"Unknown arm {arm}")

        all_res[arm] = evaluate_arm(arm, mdl, proc, bench_root, eval_suites, rep_frames, device=args.device)
        (args.output / f"{arm}_eval.json").write_text(
            json.dumps(all_res[arm], ensure_ascii=False, indent=2), encoding="utf-8"
        )
        del mdl, proc
        gc.collect()
        torch.cuda.empty_cache()

    (args.output / "summary.json").write_text(
        json.dumps(all_res, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nALL ARMS DONE -> {args.output / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()

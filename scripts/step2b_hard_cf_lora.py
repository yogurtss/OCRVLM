#!/usr/bin/env python3
"""Track 1 v2 (Hard-Density Counterfactual LoRA): match real CHAOS 11-14px multi-line difficulty.

Reuses the exact untouched eval splits and baseline_eval.json from runs/route1_step2_pilot/.
Also tests BOTH targeted_L12_16 and full_L0_17 on the high-gradient hard-density counterfactual data,
plus checks post-training reverse mechanistic metrics on the 15 held-out repeated-spelling pages!
"""

from __future__ import annotations

from argparse import ArgumentParser
import gc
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
import step2_targeted_lora_pilot as s2
from ocr_mech.config import digest

DENSE_TEMPLATES = [
    (
        "In Section 4.2, we evaluate the {w1} across multiple baseline configurations under standard "
        "experimental protocols. Previous analyses indicate that small variations in the observed data "
        "can alter the final distribution significantly. During the second pass, the {w2} remains "
        "consistent with the recorded measurements reported in Table 3 and Appendix B."
    ),
    (
        "Recent empirical studies examine how each {w1} interacts with noisy acquisition pipelines "
        "across diverse document collections. Although standard preprocessing stabilizes global layout "
        "alignment, local ambiguity persists near dense boundaries. Consequently, verifying the {w2} "
        "directly from pixel evidence is essential before aggregating downstream statistics."
    ),
    (
        "To isolate confounding factors, we first measure the {w1} using a fixed evaluation protocol "
        "without altering the underlying encoder weights. Independent replications confirm that minor "
        "shifts in typography or line spacing rarely affect coarse structure. Nevertheless, when the "
        "same {w2} reappears in the closing remark, autoregressive decoders often over-regularize it."
    ),
    (
        "Table 2 summarizes the primary {w1} observed across twelve held-out validation splits from "
        "technical publications and archival scans. Every entry was audited independently to ensure "
        "exact character-level fidelity under low resolution. In the subsequent paragraph, the {w2} "
        "illustrates why local visual support must override high-frequency lexical expectations."
    ),
]


def render_dense_block(text: str, font_path: str, font_size: int, wrap_width: int, rng: random.Random, degrade: bool) -> Image.Image:
    font = ImageFont.truetype(font_path, font_size)
    lines = textwrap.wrap(text, width=wrap_width)
    pad = rng.randint(6, 12)
    lh = max(font_size + 2, int(font_size * rng.uniform(1.16, 1.28)))
    dummy = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    w = max(int(dummy.textlength(ln, font=font)) for ln in lines) + 2 * pad
    h = lh * len(lines) + 2 * pad
    bg = rng.randint(245, 255)
    fg = rng.randint(10, 40)
    img = Image.new("RGB", (max(w, 80), max(h, 40)), (bg, bg, bg))
    draw = ImageDraw.Draw(img)
    for li, ln in enumerate(lines):
        draw.text((pad, pad + li * lh), ln, fill=(fg, fg, fg), font=font)
    if degrade:
        if rng.random() < 0.5:
            img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.35, 0.75)))
        import io

        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=rng.randint(55, 85))
        buf.seek(0)
        img = Image.open(buf).convert("RGB")
    return img


def build_hard_training_dataset(bench_root: Path, forbidden: set[str], seed: int = 20261228):
    rng = random.Random(seed + 101)
    en_fonts = s2.available_en_fonts()
    zh_font = s2.available_zh_font()

    clean_bank = []
    seen = set()
    for o, x in s2.EN_WORD_BANK:
        if o.lower() in forbidden or x.lower() in forbidden or o in seen:
            continue
        seen.add(o)
        clean_bank.append((o, x))
    rng.shuffle(clean_bank)
    clean_bank = clean_bank[:90]  # 90 x 4 = 360 dense hard paragraphs!

    records = []
    for idx, (o, x) in enumerate(clean_bank):
        tmpl = DENSE_TEMPLATES[idx % len(DENSE_TEMPLATES)]
        for case, (w1, w2) in (("OO", (o, o)), ("OX", (o, x)), ("XO", (x, o)), ("XX", (x, x))):
            txt = tmpl.format(w1=w1, w2=w2)
            records.append(
                dict(
                    kind="cf_en_dense",
                    case=case,
                    gt=txt,
                    focus_words=[w1, w2],
                    prompt="OCR:",
                    font=en_fonts[(idx + hash(case)) % len(en_fonts)],
                    font_size=rng.choice([11, 12, 13, 14]),
                    wrap_width=rng.randint(64, 78),
                    degrade=(rng.random() < 0.35),
                )
            )

    # Also add small-font Chinese BPE pairs (13-16px)
    if zh_font:
        for idx, (s_o, s_x, w_o, w_x) in enumerate(s2.ZH_PAIRS):
            for case, txt, fw in (("O", s_o, w_o), ("X", s_x, w_x)):
                records.append(
                    dict(
                        kind="cf_zh_dense",
                        case=case,
                        gt=txt,
                        focus_words=[fw],
                        prompt="OCR:",
                        font=zh_font,
                        font_size=rng.choice([13, 14, 16]),
                        wrap_width=0,
                        degrade=(rng.random() < 0.35),
                    )
                )

    # Real anchors from full_train_pool.jsonl (180 samples)
    pool = [
        json.loads(l)
        for l in (bench_root / "full_suite/full_train_pool.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    omni_pool = [r for r in pool if r.get("source") == "omnidocbench" and r.get("gt")]
    vis_norm = [r for r in pool if r.get("source") == "viscgec" and r.get("quadrant") == "Q3_degraded_normal" and r.get("gt")]
    vis_faith = [r for r in pool if r.get("source") == "viscgec" and r.get("quadrant") == "Q1_faithful" and r.get("gt")]
    rng.shuffle(omni_pool)
    rng.shuffle(vis_norm)
    rng.shuffle(vis_faith)

    for r in omni_pool[:90] + vis_norm[:60] + vis_faith[:30]:
        img_p = (bench_root / r["image"]).resolve()
        if img_p.exists():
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


def train_hard_arm(
    base_path: str,
    arm_name: str,
    layer_subset: list[int] | None,
    train_records: list[dict],
    out_dir: Path,
    device: str = "cuda:0",
    epochs: int = 3,
    lr: float = 2e-4,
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
    targets = []
    for name, _ in base_model.named_modules():
        if "language_model.layers." not in name:
            continue
        if name.rsplit(".", 1)[-1] not in attn_projs:
            continue
        if layer_subset is not None:
            m = re.search(r"language_model\.layers\.(\d+)\.", name)
            if not m or int(m.group(1)) not in layer_subset:
                continue
        targets.append(name)

    lora_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, target_modules=targets, bias="none", task_type="CAUSAL_LM"
    )
    model = get_peft_model(base_model, lora_cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"\n[{arm_name}] targets={len(targets)} | trainable={trainable:,}/{total:,} ({100*trainable/total:.3f}%)", flush=True)

    size_cfg = dict(processor.image_processor.size, longest_edge=1003520)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    total_opt_steps = max(1, (len(train_records) * epochs + grad_accum - 1) // grad_accum)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(5, int(total_opt_steps * 0.08)), num_training_steps=total_opt_steps
    )

    model.train()
    optimizer.zero_grad()
    step, opt_step = 0, 0
    stats = {"focus_ce": [], "cf_ce": [], "cf_kl": [], "anc_kl": []}

    for ep in range(1, epochs + 1):
        order = list(train_records)
        rng.shuffle(order)
        for rec in order:
            if rec["kind"] == "cf_en_dense":
                img = render_dense_block(
                    rec["gt"], rec["font"], rec["font_size"], rec["wrap_width"], rng, rec["degrade"]
                )
            elif rec["kind"] == "cf_zh_dense":
                img = s2.render_paragraph(
                    rec["gt"], rec["font"], rec["font_size"], 0, rng, rec["degrade"]
                )
            else:
                with Image.open(rec["image_path"]) as im:
                    img = im.convert("RGB")
                if rec["degrade"]:
                    img = s2.degrade_real(img, rng)

            prompt, gt_text = rec["prompt"], rec["gt"]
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

            with torch.no_grad(), model.disable_adapter():
                ref_logits = model(**f_batch, use_cache=False).logits[:, prompt_len - 1 : -1, :].float()
                ref_lp = F.log_softmax(ref_logits, dim=-1)
                ref_p = ref_lp.exp()

            stu_logits = model(**f_batch, use_cache=False).logits[:, prompt_len - 1 : -1, :].float()
            stu_lp = F.log_softmax(stu_logits, dim=-1)
            tgt = f_batch["input_ids"][:, prompt_len:]

            ce_tok = F.nll_loss(stu_lp.reshape(-1, stu_lp.size(-1)), tgt.reshape(-1), reduction="none")
            kl_tok = (ref_p * (ref_lp - stu_lp)).sum(dim=-1).reshape(-1)

            if rec["kind"] in ("cf_en_dense", "cf_zh_dense"):
                w_list = s2.token_weight_mask(
                    tok, full_ids[:prompt_len], full_ids, gt_text, rec.get("focus_words", []), focus_weight=8.0
                )
                w = torch.tensor(w_list, device=device, dtype=torch.float32)
                is_focus = (w > 1.01)
                non_focus = (~is_focus).float()
                # Strong focus CE + gentle KL on non-focus tokens
                ce_loss = (ce_tok * w).sum() / w.sum().clamp_min(1.0)
                kl_loss = (kl_tok * non_focus).sum() / non_focus.sum().clamp_min(1.0)
                loss = ce_loss + 0.3 * kl_loss
                if is_focus.any():
                    stats["focus_ce"].append(float(ce_tok[is_focus].mean().detach()))
                stats["cf_ce"].append(float(ce_loss.detach()))
                stats["cf_kl"].append(float(kl_loss.detach()))
            else:
                loss = 0.25 * ce_tok.mean() + 0.8 * kl_tok.mean()
                stats["anc_kl"].append(float(kl_tok.mean().detach()))

            (loss / grad_accum).backward()
            step += 1
            if step % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                opt_step += 1
                if opt_step % 30 == 0:
                    avg = lambda xs: sum(xs[-60:]) / max(len(xs[-60:]), 1)
                    print(
                        f"  [{arm_name}] ep={ep} opt={opt_step}/{total_opt_steps} ({time.time()-t0:.1f}s) | "
                        f"focus_ce={avg(stats['focus_ce']):.3f} cf_ce={avg(stats['cf_ce']):.3f} "
                        f"cf_kl={avg(stats['cf_kl']):.3f} anc_kl={avg(stats['anc_kl']):.3f}",
                        flush=True,
                    )

    if step % grad_accum != 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()

    adapter_dir = out_dir / arm_name / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(adapter_dir)
    print(f"[{arm_name}] Training done in {time.time()-t0:.1f}s", flush=True)

    merged = model.merge_and_unload().eval().requires_grad_(False)
    del optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()
    return merged, processor


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--repeated", type=Path, default=Path("runs/evidence/repeated-spelling"))
    p.add_argument("--output", type=Path, default=Path("runs/route1_step2b_hard"))
    p.add_argument("--arms", default="hard_targeted_L12_16,hard_full_L0_17")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    cfg = load_config(args.config)
    bench_root = Path(cfg["bench_root"])
    base_path = "/mnt/g/models/paddleocr-vl-18"

    eval_suites, forbidden = s2.select_eval_suites(bench_root)
    files = {}
    samples = repeated.roster(bench_root, args.repeated, True, files)
    design_path = args.repeated / "design.json"
    files[str(design_path)] = digest(design_path)
    rep_frames = list(hist_probe.carriers(args.repeated, samples, files))
    for s, _ in rep_frames:
        for k in ("visible", "prior"):
            if s["span"].get(k):
                forbidden.add(s["span"][k].lower())

    train_records = build_hard_training_dataset(bench_root, forbidden)
    print(
        f"Hard training pool ready: total={len(train_records)} "
        f"(cf_en_dense={sum(1 for r in train_records if r['kind']=='cf_en_dense')}, "
        f"cf_zh_dense={sum(1 for r in train_records if r['kind']=='cf_zh_dense')}, "
        f"real_anchor={sum(1 for r in train_records if r['kind']=='real_anchor')})",
        flush=True,
    )

    args.output.mkdir(parents=True, exist_ok=True)
    # Reuse baseline_eval.json from step2_pilot
    base_eval_path = Path("runs/route1_step2_pilot/baseline_eval.json")
    all_res = {}
    if base_eval_path.exists():
        all_res["baseline"] = json.loads(base_eval_path.read_text())

    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        subset = [12, 13, 14, 15, 16] if "targeted" in arm else None
        mdl, proc = train_hard_arm(
            base_path, arm, subset, train_records, args.output,
            device=args.device, epochs=args.epochs, lr=args.lr,
        )
        all_res[arm] = s2.evaluate_arm(arm, mdl, proc, bench_root, eval_suites, rep_frames, device=args.device)
        (args.output / f"{arm}_eval.json").write_text(
            json.dumps(all_res[arm], ensure_ascii=False, indent=2), encoding="utf-8"
        )
        del mdl, proc
        gc.collect()
        torch.cuda.empty_cache()

    (args.output / "summary.json").write_text(
        json.dumps(all_res, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nALL HARD ARMS DONE -> {args.output / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()

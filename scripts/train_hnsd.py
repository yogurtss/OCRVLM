#!/usr/bin/env python3
"""YAML-configured LoRA training script for Horizontal Neighbor Self-Distillation (HNSD).

Unifies training directly with Training-Free HNCD using the exact same closed-form target policy pi*:
- ``plain_sft``      : Standard cross-entropy LoRA baseline.
- ``hnsd_zero_typo`` : Pure HNSD self-distillation on clean + degraded views (zero typo supervision).
- ``hnsd_full``      : HNSD self-distillation + ground-truth character-level fidelity CE.

Uses ``peft`` ``disable_adapter()`` to evaluate the frozen reference policy pi_ref on ``[V, S_h(V)]``
without loading a second copy of the base model in GPU memory.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from ocr_mech.interventions.spatial_contrast import build_multichar_mask, horizontal_hollow_neighbors
from ocr_mech.interventions.spatial_distill import hnsd_loss

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def expand_env(value: Any) -> Any:
    if isinstance(value, str):
        return _ENV_PATTERN.sub(lambda m: os.environ.get(m.group(1), m.group(2) or ""), value)
    if isinstance(value, list):
        return [expand_env(v) for v in value]
    if isinstance(value, dict):
        return {k: expand_env(v) for k, v in value.items()}
    return value


def load_config(path: Path) -> dict[str, Any]:
    return expand_env(yaml.safe_load(path.read_text(encoding="utf8")))


def degrade_image(img, rng: random.Random, blur_range: list[float], jpeg_range: list[int]):
    """Apply realistic blur + JPEG compression to construct degraded training views."""
    from PIL import Image, ImageFilter

    out = img.copy()
    if blur_range:
        radius = rng.uniform(float(blur_range[0]), float(blur_range[1]))
        out = out.filter(ImageFilter.GaussianBlur(radius=radius))
    if jpeg_range:
        quality = rng.randint(int(jpeg_range[0]), int(jpeg_range[1]))
        buf = io.BytesIO()
        out.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        out = Image.open(buf).convert("RGB")
    return out


def load_train_records(manifest: Path, mode: str, exclude_typo_in_zero: bool) -> list[dict]:
    rows = [json.loads(l) for l in manifest.open(encoding="utf8") if l.strip()]
    if mode == "hnsd_zero_typo" and exclude_typo_in_zero:
        rows = [r for r in rows if not r.get("spans")]
    return [r for r in rows if r.get("gt") and r.get("image")]


def main():
    parser = argparse.ArgumentParser(description="Train HNSD / Plain-SFT LoRA adapter from YAML config.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mode", type=str, choices=["plain_sft", "hnsd_zero_typo", "hnsd_full"], default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true", help="Validate YAML config and dataset counts without GPU")
    args = parser.parse_args()

    cfg = load_config(args.config)
    mode = args.mode or cfg.get("mode", "hnsd_full")
    out_root = (REPO_ROOT / (args.output_root or cfg["output_root"]) / mode).resolve()
    bench_root = (REPO_ROOT / cfg["data"]["bench_root"]).resolve()
    train_manifest = (REPO_ROOT / cfg["data"]["train_manifest"]).resolve()

    if args.dry_run:
        n_rows = len(load_train_records(train_manifest, mode, bool(cfg["data"].get("exclude_typo_in_zero_typo_mode", True)))) if train_manifest.exists() else 0
        summary = {
            "experiment_name": cfg.get("experiment_name"),
            "mode": mode,
            "model": cfg["model"],
            "hnsd": cfg["hnsd"],
            "lora": cfg["lora"],
            "train_manifest": str(train_manifest),
            "train_samples": n_rows,
            "output_root": str(out_root),
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    import torch
    import torch.nn.functional as F
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor, get_cosine_schedule_with_warmup

    try:
        from peft import LoraConfig, get_peft_model
    except ImportError as exc:
        raise ImportError("peft is required for HNSD LoRA training: pip install peft") from exc

    tcfg = cfg["training"]
    hcfg = cfg["hnsd"]
    mcfg = cfg["model"]
    seed = int(tcfg.get("seed", 20261225))
    rng = random.Random(seed)
    torch.manual_seed(seed)

    records = load_train_records(train_manifest, mode, bool(cfg["data"].get("exclude_typo_in_zero_typo_mode", True)))
    if not records:
        raise ValueError(f"No usable training records in {train_manifest}")

    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "resolved_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf8")

    device = tcfg.get("device", "cuda:0")
    mpath = mcfg["path"]
    local_only = bool(mcfg.get("local_files_only", False)) or Path(mpath).exists()
    dtype = torch.bfloat16 if mcfg.get("dtype", "bfloat16") in ("bfloat16", "bf16") else torch.float16

    processor = AutoProcessor.from_pretrained(mpath, local_files_only=local_only, trust_remote_code=False)
    tok = processor.tokenizer
    base_model = AutoModelForImageTextToText.from_pretrained(
        mpath, local_files_only=local_only, trust_remote_code=False,
        dtype=dtype, attn_implementation=mcfg.get("attn_implementation", "sdpa"),
    ).to(device)

    if mcfg.get("freeze_vision", True):
        for name, param in base_model.named_parameters():
            if "language_model" not in name:
                param.requires_grad_(False)

    lora_cfg = LoraConfig(
        r=int(cfg["lora"].get("r", 16)),
        lora_alpha=int(cfg["lora"].get("lora_alpha", 32)),
        lora_dropout=float(cfg["lora"].get("lora_dropout", 0.05)),
        target_modules=list(cfg["lora"]["target_modules"]),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    vocab_size = model.get_output_embeddings().weight.shape[0]
    mc_mask = build_multichar_mask(tok, vocab_size, max_regular_id=mcfg.get("max_regular_id")) if hcfg.get("multichar_only", True) else None
    size_cfg = dict(processor.image_processor.size, longest_edge=int(cfg["data"].get("longest_edge", 1003520)))
    img_tok_id = model.config.image_token_id
    merge_sz = getattr(processor.image_processor, "merge_size", None) or getattr(model.config.vision_config, "spatial_merge_size", 2)

    epochs = int(tcfg.get("epochs", 3))
    grad_accum = int(tcfg.get("grad_accum_steps", 8))
    total_opt_steps = max(1, (len(records) * epochs) // grad_accum)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(tcfg.get("lr", 5e-5)),
        weight_decay=float(tcfg.get("weight_decay", 0.01)),
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_opt_steps * float(tcfg.get("warmup_ratio", 0.05))),
        num_training_steps=total_opt_steps,
    )

    alpha = float(hcfg.get("alpha", 2.0))
    eps = float(hcfg.get("eps", 1e-3))
    ce_weight = 0.0 if mode == "hnsd_zero_typo" else float(hcfg.get("ce_weight", 0.25))
    deg_prob = float(hcfg.get("degraded_prob", 0.35))
    max_seq_len = int(cfg["data"].get("max_seq_len", 1536))

    log_path = out_root / "train_log.jsonl"
    global_step = 0
    opt_step = 0
    optimizer.zero_grad()
    t0 = time.perf_counter()

    lm = model.base_model.model.model.language_model
    lm_head = model.get_output_embeddings()

    for epoch in range(1, epochs + 1):
        order = list(records)
        rng.shuffle(order)
        for rec in order:
            global_step += 1
            img = Image.open((bench_root / rec["image"]).resolve()).convert("RGB")
            is_deg = mode != "plain_sft" and (rng.random() < deg_prob)
            if is_deg:
                img = degrade_image(img, rng, hcfg.get("blur_radius_range", [1.4, 2.6]), hcfg.get("jpeg_quality_range", [35, 70]))

            prompt = rec.get("prompt") or "OCR:"
            gt_text = rec["gt"]
            msgs_prompt = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
            msgs_full = msgs_prompt + [{"role": "assistant", "content": [{"type": "text", "text": gt_text}]}]

            p_batch = processor.apply_chat_template(
                msgs_prompt, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
                processor_kwargs={"images_kwargs": {"size": size_cfg}},
            )
            f_batch = processor.apply_chat_template(
                msgs_full, tokenize=True, add_generation_prompt=False, return_dict=True, return_tensors="pt",
                processor_kwargs={"images_kwargs": {"size": size_cfg}},
            ).to(device)

            if f_batch["input_ids"].shape[1] > max_seq_len:
                continue

            prompt_len = p_batch["input_ids"].shape[1]
            labels = f_batch["input_ids"].clone()
            labels[:, :prompt_len] = -100

            if mode == "plain_sft":
                out = model(**f_batch, labels=labels, use_cache=False)
                loss = out.loss
                metrics = {"kl_loss": 0.0, "ce_loss": float(loss.detach().item()), "total_loss": float(loss.detach().item())}
            else:
                # Capture single-pass ViT embeddings + position_ids without extra vision pass
                captured = {}
                def _cap_hook(mod, args, kwargs):
                    captured["inputs_embeds"] = kwargs["inputs_embeds"]
                    captured["position_ids"] = kwargs["position_ids"]
                    raise StopIteration()
                h = lm.register_forward_pre_hook(_cap_hook, with_kwargs=True)
                try:
                    with torch.no_grad():
                        model(**f_batch, use_cache=False)
                except StopIteration:
                    pass
                finally:
                    h.remove()

                emb_s = captured["inputs_embeds"].detach()
                pos_1 = captured["position_ids"].detach()
                attn_1 = f_batch["attention_mask"]

                grid = f_batch["image_grid_thw"][0].tolist()
                gh, gw = int(grid[1] // merge_sz), int(grid[2] // merge_sz)
                vis_idx = (f_batch["input_ids"][0] == img_tok_id).nonzero().flatten()

                emb_n = emb_s.clone()
                if len(vis_idx) == gh * gw and gw >= 3:
                    emb_n[0, vis_idx, :] = horizontal_hollow_neighbors(emb_s[0, vis_idx, :], gh, gw)

                # Frozen reference pi_ref on [V, S_h(V)] using zero-extra-VRAM disable_adapter()
                with torch.no_grad(), model.disable_adapter():
                    cat_emb = torch.cat([emb_s, emb_n], dim=0)
                    pos_dim = 1 if pos_1.ndim == 3 else 0
                    cat_pos = torch.cat([pos_1, pos_1], dim=pos_dim)
                    cat_attn = torch.cat([attn_1, attn_1], dim=0)
                    ref_out = lm(inputs_embeds=cat_emb, position_ids=cat_pos, attention_mask=cat_attn, use_cache=False)
                    ref_lg = lm_head(ref_out.last_hidden_state)
                    ref_lg_s = ref_lg[0:1, :-1, :]
                    ref_lg_n = ref_lg[1:2, :-1, :]

                # Single-pass trainable student on real visual embeddings V only (never S_h(V))
                stu_out = lm(inputs_embeds=emb_s, position_ids=pos_1, attention_mask=attn_1, use_cache=False)
                stu_lg = lm_head(stu_out.last_hidden_state)[:, :-1, :]
                shift_labels = labels[:, 1:]

                loss, metrics = hnsd_loss(
                    stu_lg,
                    ref_lg_s,
                    ref_lg_n,
                    shift_labels,
                    alpha=alpha,
                    eps=eps,
                    ce_weight=ce_weight,
                    multichar_mask=mc_mask,
                    is_degraded=torch.tensor([is_deg], device=device),
                )

            (loss / grad_accum).backward()

            if global_step % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg.get("max_grad_norm", 1.0)))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                opt_step += 1

                if opt_step % int(tcfg.get("log_every_steps", 20)) == 0:
                    entry = {
                        "epoch": epoch,
                        "opt_step": opt_step,
                        "lr": round(scheduler.get_last_lr()[0], 8),
                        "is_degraded": is_deg,
                        "elapsed_s": round(time.perf_counter() - t0, 1),
                        **{k: round(v, 5) for k, v in metrics.items()},
                    }
                    with log_path.open("a", encoding="utf8") as fl:
                        fl.write(json.dumps(entry) + "\n")
                    print(f"[epoch {epoch} step {opt_step}/{total_opt_steps}] {entry}", flush=True)

                if opt_step % int(tcfg.get("save_every_steps", 200)) == 0:
                    ckpt = out_root / f"checkpoint-{opt_step}"
                    model.save_pretrained(ckpt)

    final_dir = out_root / "final_adapter"
    model.save_pretrained(final_dir)
    print(f"Saved final LoRA adapter to {final_dir}", flush=True)


if __name__ == "__main__":
    main()

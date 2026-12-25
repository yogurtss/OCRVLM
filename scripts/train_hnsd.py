#!/usr/bin/env python3
"""YAML-configured LoRA training script for unconfounded HNSD and matched baselines.

Supports strictly aligned training arms (identical sample pool, identical degradation schedule,
identical optimizer step budget):
- ``plain_sft``        : Standard cross-entropy LoRA baseline (with matched clean + degraded views).
- ``plain_sft_notypo`` : Matched typo-free sample control for ``hnsd_zero_typo``.
- ``sft_ref_kl``       : SFT + KL(pi_ref || pi_theta) control (alpha=0, isolates pure reference KL).
- ``vcsd_2d``          : Isotropic 2D Gaussian / content-erased visual contrastive self-distillation control.
- ``hnsd_zero_typo``   : Zero-typo HNSD self-distillation with zero-label horizontal patch-swap
                         counterfactual conflict views (exposes conflict states without typo labels).
- ``hnsd_full``        : Full HNSD self-distillation + ground-truth character-level fidelity CE.

Uses ``peft`` ``disable_adapter()`` to evaluate the frozen reference policy ``pi_ref`` on ``[V, S(V)]``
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

from ocr_mech.config import digest, save  # noqa: E402
from ocr_mech.data.server import check_ratio, composition, sample_groups, write_rows  # noqa: E402
from ocr_mech.experiments.records import provenance, record_run, snapshot_config  # noqa: E402
from ocr_mech.interventions.spatial_contrast import build_multichar_mask, build_reference_grid  # noqa: E402
from ocr_mech.interventions.spatial_distill import hnsd_loss, swap_horizontal_visual_patches  # noqa: E402

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")

ALL_MODES = (
    "plain_sft",
    "plain_sft_notypo",
    "sft_ref_kl",
    "vcsd_2d",
    "hnsd_zero_typo",
    "hnsd_full",
)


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


def resolve_train_manifest(cfg: dict[str, Any]) -> Path:
    primary = (REPO_ROOT / cfg["data"]["train_manifest"]).resolve()
    if primary.exists():
        return primary
    fallback_rel = cfg["data"].get("fallback_train_manifest")
    if fallback_rel:
        fb = (REPO_ROOT / fallback_rel).resolve()
        if fb.exists():
            return fb
    return primary


def load_train_records(manifest: Path, mode: str, exclude_typo_in_zero: bool) -> list[dict]:
    with manifest.open(encoding="utf8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if mode in ("hnsd_zero_typo", "plain_sft_notypo") and exclude_typo_in_zero:
        rows = [r for r in rows if not r.get("spans")]
    return [r for r in rows if r.get("gt") and r.get("image")]


def resolve_mode_hyperparams(mode: str, hcfg: dict[str, Any]) -> dict[str, Any]:
    """Return unconfounded per-mode distillation settings under identical image/augmentation stream."""
    base_alpha = float(hcfg.get("alpha", 2.0))
    eps = float(hcfg.get("eps", 1e-3))
    base_ce = float(hcfg.get("ce_weight", 0.25))
    swap_prob = float(hcfg.get("counterfactual_swap_prob", 0.40))
    ref_mode = str(hcfg.get("reference_mode", "horizontal"))

    if mode in ("plain_sft", "plain_sft_notypo"):
        return {"is_sft_only": True, "alpha": 0.0, "eps": eps, "ce_weight": 1.0, "swap_prob": 0.0, "reference_mode": "none"}
    if mode == "sft_ref_kl":
        return {"is_sft_only": False, "alpha": 0.0, "eps": eps, "ce_weight": base_ce, "swap_prob": 0.0, "reference_mode": "identical"}
    if mode == "vcsd_2d":
        return {"is_sft_only": False, "alpha": base_alpha, "eps": eps, "ce_weight": base_ce, "swap_prob": 0.0, "reference_mode": "2d_gaussian"}
    if mode == "hnsd_zero_typo":
        return {"is_sft_only": False, "alpha": base_alpha, "eps": eps, "ce_weight": 0.0, "swap_prob": swap_prob, "reference_mode": ref_mode}
    if mode == "hnsd_full":
        return {"is_sft_only": False, "alpha": base_alpha, "eps": eps, "ce_weight": base_ce, "swap_prob": float(hcfg.get("full_swap_prob", 0.15)), "reference_mode": ref_mode}
    raise ValueError(f"Unsupported mode: {mode}")


def main():
    parser = argparse.ArgumentParser(description="Train HNSD / matched LoRA baselines from YAML config.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mode", type=str, choices=list(ALL_MODES), default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--model-path", help="Override the base checkpoint for a separate training run")
    parser.add_argument("--bench-root", type=Path)
    parser.add_argument("--train-manifest", type=Path)
    parser.add_argument("--ratio", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--tag")
    parser.add_argument("--dry-run", action="store_true", help="Validate YAML config and dataset counts without GPU")
    args = parser.parse_args()

    cfg = load_config(args.config)
    mode = args.mode or cfg.get("mode", "hnsd_full")
    cfg["mode"] = mode
    if args.model_path:
        cfg["model"]["path"] = args.model_path
    cfg["output_root"] = str((REPO_ROOT / (args.output_root or cfg["output_root"])).resolve())
    out_root = Path(cfg["output_root"]) / mode
    data = cfg["data"]
    original = (REPO_ROOT / data["bench_root"]).resolve()
    bench_root = (REPO_ROOT / (args.bench_root or original)).resolve()
    for key in ("train_manifest", "fallback_train_manifest", "eval_manifest"):
        if data.get(key):
            path = Path(data[key])
            # Older YAML files used paths prefixed with the repository's benchmark root.
            if not path.is_absolute() and (REPO_ROOT / path).is_relative_to(original):
                path = (REPO_ROOT / path).relative_to(original)
            data[key] = str((bench_root / path).resolve())
    data["bench_root"] = str(bench_root)
    if args.train_manifest:
        data["train_manifest"] = str(bench_root / args.train_manifest)
        data.pop("fallback_train_manifest", None)
    train_manifest = resolve_train_manifest(cfg)
    data["train_manifest"] = str(train_manifest)
    data.pop("fallback_train_manifest", None)
    if args.seed is not None:
        cfg["training"]["seed"] = args.seed
    seed = int(cfg["training"]["seed"])
    ratio = check_ratio(args.ratio if args.ratio is not None else data.get("ratio", 1))
    data["ratio"] = ratio
    exclude_typo = bool(data.get("exclude_typo_in_zero_typo_mode", True))
    mode_hparams = resolve_mode_hyperparams(mode, cfg["hnsd"])

    cfg["mode_effective"] = mode_hparams

    def selection():
        rows = load_train_records(train_manifest, mode, exclude_typo)
        return rows, sample_groups(rows, seed, ratio, data.get("source_ratios"))

    if args.dry_run:
        n_rows = len(selection()[1]) if train_manifest.exists() else 0
        summary = {
            "experiment_name": cfg.get("experiment_name"),
            "mode": mode,
            "mode_effective": mode_hparams,
            "model": cfg["model"],
            "hnsd": cfg["hnsd"],
            "lora": cfg["lora"],
            "train_manifest": str(train_manifest),
            "train_samples": n_rows, "ratio": ratio, "seed": seed,
            "align_augmentation": bool(cfg["hnsd"].get("align_augmentation", True)),
            "output_root": str(out_root),
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    with record_run(out_root, "train", args.tag or cfg.get("tag")) as (record, folder):
        snapshot_config(record, folder, cfg, [args.config])
        original_rows, rows = selection()
        records = [dict(row, image=str((bench_root / row["image"]).resolve())) for row in rows]
        record["datasets"]["train"] = dict(
            manifest=str(train_manifest), source_sha256=digest(train_manifest), seed=seed,
            ratio=ratio, source_ratios=data.get("source_ratios", {}), before=composition(original_rows), selected=composition(records),
        )
        if (out_root / "final_adapter").exists():
            raise FileExistsError(f"Adapter already exists in {out_root}. Use a new --output-root")
        write_rows(out_root / "training.jsonl", records)
        record["datasets"]["train"]["selected_sha256"] = digest(out_root / "training.jsonl")
        (out_root / "resolved_config.yaml").write_bytes((folder / "resolved.yaml").read_bytes())
        save(folder / "experiment.json", record)
        train(cfg, mode_hparams, records, out_root, record)
        save(out_root / "final_adapter" / "experiment.json", provenance(record))


def train(cfg, mode_hparams, records, out_root, record):
    bench_root = Path(cfg["data"]["bench_root"])
    import torch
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
    swap_gen = torch.Generator(device="cpu").manual_seed(seed + 17)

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

    targets = list(cfg["lora"]["target_modules"])
    if mcfg.get("freeze_vision", True):
        targets = [name for name, _ in base_model.named_modules()
                   if "language_model" in name and name.rsplit(".", 1)[-1] in targets]
        if not targets:
            raise ValueError("No language-model LoRA targets found")
    lora_cfg = LoraConfig(
        r=int(cfg["lora"].get("r", 16)),
        lora_alpha=int(cfg["lora"].get("lora_alpha", 32)),
        lora_dropout=float(cfg["lora"].get("lora_dropout", 0.05)),
        target_modules=targets,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    if any(p.requires_grad and "lora_" not in name for name, p in model.named_parameters()):
        raise RuntimeError("Only LoRA parameters may be trained")
    model.print_trainable_parameters()

    vocab_size = model.get_output_embeddings().weight.shape[0]
    mc_mask = build_multichar_mask(tok, vocab_size, max_regular_id=mcfg.get("max_regular_id")) if hcfg.get("multichar_only", True) else None
    size_cfg = dict(processor.image_processor.size, longest_edge=int(cfg["data"].get("longest_edge", 1003520)))
    img_tok_id = model.config.image_token_id
    merge_sz = getattr(processor.image_processor, "merge_size", None) or getattr(model.config.vision_config, "spatial_merge_size", 2)

    epochs = int(tcfg.get("epochs", 3))
    grad_accum = int(tcfg.get("grad_accum_steps", 8))
    total_opt_steps = max(1, (len(records) * epochs + grad_accum - 1) // grad_accum)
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

    alpha = mode_hparams["alpha"]
    eps = mode_hparams["eps"]
    ce_weight = mode_hparams["ce_weight"]
    swap_prob = mode_hparams["swap_prob"]
    ref_mode = mode_hparams["reference_mode"]
    is_sft_only = mode_hparams["is_sft_only"]

    align_aug = bool(hcfg.get("align_augmentation", True))
    deg_prob = float(hcfg.get("degraded_prob", 0.35))
    dilation = int(hcfg.get("dilation", 1))
    top_k = int(hcfg.get("top_k", 0))
    min_prob = float(hcfg.get("min_prob", 0.0))
    max_top1_gain = float(hcfg["max_top1_gain"]) if hcfg.get("max_top1_gain") is not None else None
    max_gain_clip = float(hcfg["max_gain_clip"]) if hcfg.get("max_gain_clip") is not None else None
    n_patch_swaps = int(hcfg.get("n_patch_swaps", 2))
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
            img = Image.open((bench_root / rec["image"]).resolve()).convert("RGB")
            # Identical RNG draw across all modes when align_augmentation=True (eliminates augmentation confound!)
            deg_draw = rng.random()
            swap_draw = rng.random()
            is_deg = (deg_draw < deg_prob) if (align_aug or not is_sft_only) else False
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

            if is_sft_only:
                out = model(**f_batch, labels=labels, use_cache=False)
                loss = out.loss
                is_swapped = False
                metrics = {"kl_loss": 0.0, "ce_loss": float(loss.detach().item()), "total_loss": float(loss.detach().item())}
            else:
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

                # Zero-label counterfactual conflict view on clean images: swap interior columns along rows
                is_swapped = (not is_deg) and (swap_draw < swap_prob) and (len(vis_idx) == gh * gw and gw >= 5)
                if is_swapped:
                    emb_s = emb_s.clone()
                    v_cpu = emb_s[0, vis_idx, :].detach().cpu()
                    emb_s[0, vis_idx, :] = swap_horizontal_visual_patches(
                        v_cpu, gh, gw, n_swaps=n_patch_swaps, generator=swap_gen
                    ).to(device=device, dtype=emb_s.dtype)

                emb_n = emb_s.clone()
                if len(vis_idx) == gh * gw and gw >= 3 and ref_mode != "identical":
                    emb_n[0, vis_idx, :] = build_reference_grid(
                        emb_s[0, vis_idx, :], gh, gw, reference_mode=ref_mode, dilation=dilation
                    )

                with torch.no_grad(), model.disable_adapter():
                    cat_emb = torch.cat([emb_s, emb_n], dim=0)
                    pos_dim = 1 if pos_1.ndim == 3 else 0
                    cat_pos = torch.cat([pos_1, pos_1], dim=pos_dim)
                    cat_attn = torch.cat([attn_1, attn_1], dim=0)
                    ref_out = lm(inputs_embeds=cat_emb, position_ids=cat_pos, attention_mask=cat_attn, use_cache=False)
                    ref_lg = lm_head(ref_out.last_hidden_state)
                    ref_lg_s = ref_lg[0:1, :-1, :]
                    ref_lg_n = ref_lg[1:2, :-1, :]

                # Student sees only emb_s (never S(emb_s)); on swapped views disable GT CE since visible glyph changed
                stu_out = lm(inputs_embeds=emb_s, position_ids=pos_1, attention_mask=attn_1, use_cache=False)
                stu_lg = lm_head(stu_out.last_hidden_state)[:, :-1, :]
                shift_labels = labels[:, 1:]
                step_ce_weight = 0.0 if is_swapped else ce_weight

                loss, metrics = hnsd_loss(
                    stu_lg,
                    ref_lg_s,
                    ref_lg_n,
                    shift_labels,
                    alpha=alpha,
                    eps=eps,
                    ce_weight=step_ce_weight,
                    multichar_mask=mc_mask,
                    is_degraded=torch.tensor([is_deg], device=device),
                    top_k=top_k,
                    min_prob=min_prob,
                    max_top1_gain=max_top1_gain,
                    max_gain_clip=max_gain_clip,
                )

            global_step += 1
            (loss / grad_accum).backward()

            if global_step % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg.get("max_grad_norm", 1.0)))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                opt_step += 1

                if opt_step % int(tcfg.get("log_every_steps", 20)) == 0:
                    entry = {
                        "experiment_id": record["id"], "config_sha256": record["config_sha256"],
                        "epoch": epoch,
                        "opt_step": opt_step,
                        "lr": round(scheduler.get_last_lr()[0], 8),
                        "is_degraded": is_deg,
                        "is_swapped": is_swapped,
                        "elapsed_s": round(time.perf_counter() - t0, 1),
                        **{k: round(v, 5) for k, v in metrics.items()},
                    }
                    with log_path.open("a", encoding="utf8") as fl:
                        fl.write(json.dumps(entry) + "\n")
                    print(f"[epoch {epoch} step {opt_step}/{total_opt_steps}] {entry}", flush=True)

                if opt_step % int(tcfg.get("save_every_steps", 200)) == 0:
                    ckpt = out_root / f"checkpoint-{opt_step}"
                    model.save_pretrained(ckpt)

    if global_step == 0:
        raise ValueError("No training samples fit max_seq_len")
    remainder = global_step % grad_accum
    if remainder:
        for param in model.parameters():
            if param.grad is not None:
                param.grad.mul_(grad_accum / remainder)
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg.get("max_grad_norm", 1.0)))
        optimizer.step()
        opt_step += 1
    record.update(used_examples=global_step, optimizer_steps=opt_step, last_metrics=metrics)
    final_dir = out_root / "final_adapter"
    model.save_pretrained(final_dir)
    print(f"Saved final LoRA adapter to {final_dir}", flush=True)


if __name__ == "__main__":
    main()

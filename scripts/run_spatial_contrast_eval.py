#!/usr/bin/env python3
"""Run full Baseline vs HNCD (1D Horizontal Neighbor-Contrastive Decoding) evaluation
on mini_paddle_dev.jsonl or blind mini_paddle_lock.jsonl for PaddleOCR-VL-1.6 / 1.8."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from PIL import Image
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from ocr_mech.interventions.spatial_contrast import build_multichar_mask, generate_hncd
import eval_mini_suite as em

BENCH_ROOT = REPO_ROOT / "data" / "benchmarks"


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.open(encoding="utf8") if l.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="runs/local-model")
    parser.add_argument("--arch", type=str, choices=["paddle", "ovis"], default="paddle")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--alpha", type=float, default=2.0)
    parser.add_argument("--eps", type=float, default=1e-3)
    parser.add_argument("--all-steps", action="store_true", help="Disable multichar-only gating (ablation)")
    parser.add_argument("--max-samples", type=int, default=0, help="Optional cap for quick sanity check")
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    records = load_jsonl(args.manifest)
    if args.max_samples > 0:
        records = records[: args.max_samples]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done_ids = set()
    if args.out.exists():
        for r in load_jsonl(args.out):
            done_ids.add(r["sample_id"])
    print(f"Manifest={args.manifest.name} (n={len(records)}, cached={len(done_ids)}) | arch={args.arch} model={args.model} | alpha={args.alpha} eps={args.eps} mc_only={not args.all_steps}", flush=True)

    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    tok = processor.tokenizer
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, local_files_only=True, trust_remote_code=False,
        dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to(args.device).eval()

    V = model.get_output_embeddings().weight.shape[0]
    max_reg = 100272 if args.arch == "paddle" else None
    mc_mask = None if args.all_steps else build_multichar_mask(tok, V, max_regular_id=max_reg)
    eos_id = tok.eos_token_id
    merge_sz = getattr(processor.image_processor, "merge_size", None)

    ovis_prompts = None
    size_cfg = None
    if args.arch == "paddle":
        size_cfg = dict(processor.image_processor.size, longest_edge=1003520)
    else:
        pdir = Path(args.model) / "prompts"
        ovis_prompts = {
            "text": (pdir / "plain_ocr.txt").read_text(encoding="utf8").strip(),
            "table": (pdir / "document_markdown.txt").read_text(encoding="utf8").strip(),
            "formula": (pdir / "formula_recognition.txt").read_text(encoding="utf8").strip(),
        }

    t_all = time.perf_counter()
    with args.out.open("a", encoding="utf8") as fout:
        for idx, rec in enumerate(records, 1):
            sid = rec["sample_id"]
            if sid in done_ids:
                continue
            img = Image.open((BENCH_ROOT / rec["image"]).resolve()).convert("RGB")
            if args.arch == "ovis":
                prompt = ovis_prompts.get(rec["task"], ovis_prompts["text"])
                msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
                batch = processor.apply_chat_template(
                    msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
                ).to(args.device)
            else:
                prompt = rec.get("prompt") or "OCR:"
                msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
                batch = processor.apply_chat_template(
                    msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
                    processor_kwargs={"images_kwargs": {"size": size_cfg}},
                ).to(args.device)

            max_new = 1024 if rec["task"] == "table" else 512
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            if args.alpha == 0.0:
                with torch.inference_mode():
                    out = model.generate(**batch, do_sample=False, max_new_tokens=max_new, use_cache=True)
                gids = out[0, batch["input_ids"].shape[1] :].tolist()
                n_chg = 0
            else:
                gids, n_chg = generate_hncd(
                    model, batch, eos_id, mc_mask, alpha=args.alpha, eps=args.eps,
                    max_new_tokens=max_new, merge_size=merge_sz,
                )
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0

            pred = processor.decode(gids, skip_special_tokens=True)
            row = {
                "sample_id": sid,
                "source": rec["source"],
                "quadrant": rec["quadrant"],
                "task": rec["task"],
                "pred": pred,
                "n_tokens": len(gids),
                "latency_s": round(dt, 4),
                "triggers": n_chg,
            }
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()

            if idx % 50 == 0 or idx == len(records):
                print(f"  [{idx:3d}/{len(records)}] elapsed={time.perf_counter()-t_all:.1f}s last={sid} ({len(gids)} tok, chg={n_chg}, {dt:.2f}s)", flush=True)

    score = em.evaluate(args.manifest, args.out, args.baseline)
    score_path = args.out.with_suffix(".score.json")
    score_path.write_text(json.dumps(score, ensure_ascii=False, indent=2), encoding="utf8")
    print("\n================ FOUR-QUADRANT SCORECARD ================")
    print(json.dumps(score, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run PaddleOCR-VL (1.6 / 1.8) inference on the block-level mini benchmark suite and cache predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from PIL import Image
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_ROOT = REPO_ROOT / "data" / "benchmarks"
MINI_ROOT = BENCH_ROOT / "mini_suite"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf8") if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="runs/local-model")
    parser.add_argument("--manifest", type=Path, default=MINI_ROOT / "mini_paddle_dev.jsonl")
    parser.add_argument("--out", type=Path, default=MINI_ROOT / "baseline_cache" / "paddle16_mini_paddle_dev.jsonl")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--max-pixels", type=int, default=1003520)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    records = load_jsonl(args.manifest)
    if args.limit > 0:
        records = records[: args.limit]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    done_ids = set()
    if args.out.exists():
        for r in load_jsonl(args.out):
            done_ids.add(r["sample_id"])
    print(f"Loaded {len(records)} samples ({len(done_ids)} already cached in {args.out})", flush=True)

    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(args.device).eval()

    size_cfg = dict(processor.image_processor.size, longest_edge=args.max_pixels)
    t_all = time.perf_counter()

    with args.out.open("a", encoding="utf8") as fout:
        for idx, rec in enumerate(records, 1):
            sid = rec["sample_id"]
            if sid in done_ids:
                continue

            img_path = (BENCH_ROOT / rec["image"]).resolve()
            img = Image.open(img_path).convert("RGB")
            prompt = rec.get("prompt") or "OCR:"
            msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
            batch = processor.apply_chat_template(
                msgs,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                processor_kwargs={"images_kwargs": {"size": size_cfg}},
            ).to(args.device)

            max_new = 1024 if rec["task"] == "table" else 512
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                out = model.generate(**batch, do_sample=False, max_new_tokens=max_new, use_cache=True)
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0

            gen_ids = out[0, batch["input_ids"].shape[1] :].tolist()
            pred = processor.decode(gen_ids, skip_special_tokens=True)

            row = {
                "sample_id": sid,
                "source": rec["source"],
                "quadrant": rec["quadrant"],
                "task": rec["task"],
                "pred": pred,
                "gen_ids": gen_ids,
                "n_tokens": len(gen_ids),
                "latency_s": round(dt, 4),
                "triggers": 0,
            }
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()

            if idx % 25 == 0 or idx == len(records):
                elapsed = time.perf_counter() - t_all
                print(f"[{idx:3d}/{len(records)}] elapsed={elapsed:.1f}s last={sid} ({len(gen_ids)} tok, {dt:.2f}s)", flush=True)

    print(f"Done! Total wall time: {time.perf_counter() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()

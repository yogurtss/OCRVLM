"""Check frozen prompt, M-RoPE extension and candidate log probabilities against a full forward."""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch
from PIL import Image

from ocr_mech.adapters.benchmark import BenchmarkModel
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, read
from ocr_mech.data.server import read_rows
from ocr_mech.interventions.span_fusion import score_paths


@torch.inference_mode()
def verify(adapter, context, image, row, ids):
    """Use unpadded batch size one in both passes to avoid comparing different kernels."""
    native = adapter.prepare(image, row)
    prompt = context.prepare([image], "text")
    if set(native) != set(prompt) or not all(torch.equal(native[k], prompt[k]) for k in native):
        raise ValueError("Benchmark and replay prompts differ")
    n = native["input_ids"].shape[-1]
    tokens = native["input_ids"].new_tensor([ids])
    extended = dict(native)
    for key, addition in (
        ("input_ids", tokens),
        ("attention_mask", torch.ones_like(tokens)),
        ("mm_token_type_ids", torch.zeros_like(tokens)),
        ("token_type_ids", torch.zeros_like(tokens)),
    ):
        if key in extended:
            extended[key] = torch.cat([native[key], addition], dim=-1)
    if "position_ids" in extended:
        raise ValueError("Expect native position inference")
    states = adapter.model.model(**extended, use_cache=False).last_hidden_state[0, n - 1 :]
    labels = tokens.new_tensor(ids + [context.tok.eos_token_id])
    direct = context.head(states).float().log_softmax(-1).gather(1, labels[:, None]).flatten()
    replay = direct.new_tensor(score_paths(context, image, [ids])[0])
    torch.testing.assert_close(direct, replay, rtol=1e-5, atol=1e-5)
    return {"length": len(ids), "max_difference": (direct - replay).abs().max().item()}


@torch.inference_mode()
def main(args):
    spec = read(args.folder / "run.json")
    source = args.folder.parent / "manifest.jsonl"
    if digest(source) != spec["manifest_sha256"]:
        raise ValueError("Stale inputs")
    adapter = BenchmarkModel(spec["model"], spec["runtime"], args.device)
    context = line_context(spec["model"], spec["runtime"], args.device, adapter=adapter)
    checked = []
    for r in read_rows(source):
        if r["task"] != "text":
            continue
        with Image.open(args.bench_root / r["image"]) as im:
            image = im.convert("RGB")
        # An arbitrary text path suffices. Never decode or select using its log probability.
        checked.append(verify(adapter, context, image, r, context.encode(r["gt"])))
        if len(checked) >= args.count:
            break
    if not checked:
        raise ValueError("Missing text lines")
    print(json.dumps({"model": spec["model"]["arch"], "checks": checked}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--bench-root", type=Path, default=os.getenv("OCR_BENCH_ROOT", "data/benchmarks")
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--count", type=int, default=3)
    main(parser.parse_args())

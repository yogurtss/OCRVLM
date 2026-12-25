#!/usr/bin/env python3
"""YAML-configured evaluation runner for HNCD across single or multiple GPUs.

Supports:
- ``configs/hncd_mini.yaml`` (375-block blind lockbox reproduction)
- ``configs/hncd_full.yaml`` (full-scale server benchmark across CHAOS / VisCGEC / OmniDoc / Real5)
- Environment-variable path expansion ``${VAR:-default}`` for offline servers
- Multi-GPU sharding via ``--num-shards N --shard-index k`` + ``--merge-only``
- Resumable per-sample JSONL checkpoints and automatic 4-quadrant + TEDS/TEDS-S scorecards & ``summary.md``
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import eval_mini_suite as em

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def expand_env(value: Any) -> Any:
    """Recursively expand ``${VAR:-default}`` placeholders in loaded YAML structures."""
    if isinstance(value, str):
        def _repl(match: re.Match[str]) -> str:
            var, default = match.group(1), match.group(2) or ""
            return os.environ.get(var, default)
        return _ENV_PATTERN.sub(_repl, value)
    if isinstance(value, list):
        return [expand_env(v) for v in value]
    if isinstance(value, dict):
        return {k: expand_env(v) for k, v in value.items()}
    return value


def load_config(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf8"))
    return expand_env(raw)


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf8") if line.strip()]


def shard_path(base_out: Path, num_shards: int, shard_index: int) -> Path:
    if num_shards <= 1:
        return base_out
    return base_out.with_name(f"{base_out.stem}.shard{shard_index}of{num_shards}{base_out.suffix}")


def merge_shards(base_out: Path, num_shards: int) -> Path:
    if num_shards <= 1:
        return base_out
    seen: dict[str, dict] = {}
    for idx in range(num_shards):
        sp = shard_path(base_out, num_shards, idx)
        for row in load_jsonl(sp):
            seen[row["sample_id"]] = row
    base_out.parent.mkdir(parents=True, exist_ok=True)
    with base_out.open("w", encoding="utf8") as fout:
        for row in seen.values():
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
    return base_out


def resolve_dtype(name: str):
    import torch
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if name.lower() not in mapping:
        raise ValueError(f"Unsupported dtype: {name}")
    return mapping[name.lower()]


def run_model_methods(
    cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    methods: list[dict[str, Any]],
    records: list[dict],
    out_root: Path,
    bench_root: Path,
    device: str,
    num_shards: int,
    shard_index: int,
) -> None:
    from PIL import Image
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from ocr_mech.interventions.spatial_contrast import (
        build_multichar_mask,
        build_subword_continuation_tables,
        build_table_struct_vocab,
        generate_hncd,
        resolve_eos_ids,
    )

    mname = model_cfg["name"]
    arch = model_cfg["arch"]
    mpath = model_cfg["path"]
    local_only = bool(model_cfg.get("local_files_only", False)) or Path(mpath).exists()
    rt = cfg["runtime"]
    dtype = resolve_dtype(rt.get("dtype", "bfloat16"))
    attn_impl = rt.get("attn_implementation", "sdpa")
    max_new_map = rt.get("max_new_tokens", {"text": 512, "formula": 512, "table": 1024})
    resume = bool(rt.get("resume", True))

    shard_recs = [r for i, r in enumerate(records) if i % num_shards == shard_index]
    print(f"[{mname}] Loading {mpath} (arch={arch}, local_only={local_only}, shard={shard_index}/{num_shards}, n={len(shard_recs)})", flush=True)

    processor = AutoProcessor.from_pretrained(mpath, local_files_only=local_only, trust_remote_code=False)
    tok = processor.tokenizer
    model = AutoModelForImageTextToText.from_pretrained(
        mpath,
        local_files_only=local_only,
        trust_remote_code=False,
        dtype=dtype,
        attn_implementation=attn_impl,
    ).to(device).eval()

    vocab_size = model.get_output_embeddings().weight.shape[0]
    max_reg = model_cfg.get("max_regular_id")
    mc_mask_cached = build_multichar_mask(tok, vocab_size, max_regular_id=max_reg)
    cont_tables_cached = build_subword_continuation_tables(tok, vocab_size, max_regular_id=max_reg)
    struct_vocab_cached = build_table_struct_vocab(tok, vocab_size)
    eos_ids = resolve_eos_ids(model, tok)
    merge_sz = getattr(processor.image_processor, "merge_size", None)

    size_cfg = None
    ovis_prompts = None
    if arch == "paddle":
        size_cfg = dict(processor.image_processor.size, longest_edge=int(rt.get("longest_edge", 1003520)))
    elif arch == "ovis":
        pdir = Path(mpath) / "prompts"
        if pdir.exists():
            ovis_prompts = {
                "text": (pdir / "plain_ocr.txt").read_text(encoding="utf8").strip(),
                "table": (pdir / "document_markdown.txt").read_text(encoding="utf8").strip(),
                "formula": (pdir / "formula_recognition.txt").read_text(encoding="utf8").strip(),
            }
        else:
            ovis_prompts = {
                "text": "Extract all visible text faithfully without correction.",
                "table": "Convert the table into HTML format faithfully.",
                "formula": "Convert the formula into LaTeX format.",
            }
    else:
        raise ValueError(f"Unsupported arch: {arch}")

    for mth in methods:
        method_name = mth["name"]
        alpha = float(mth.get("alpha", 2.0))
        eps = float(mth.get("eps", 1e-3))
        mc_only = bool(mth.get("multichar_only", True))
        mc_mask = mc_mask_cached if mc_only else None
        ref_mode = str(mth.get("reference_mode", "none" if alpha == 0.0 else "horizontal"))
        dilation = int(mth.get("dilation", 1))
        top_k = int(mth.get("top_k", 0))
        min_prob = float(mth.get("min_prob", 0.0))
        max_top1_gain = float(mth["max_top1_gain"]) if mth.get("max_top1_gain") is not None else None
        max_gain_clip = float(mth["max_gain_clip"]) if mth.get("max_gain_clip") is not None else None
        sharpness_ref = float(mth.get("sharpness_ref", 0.0))
        length_penalty = float(mth.get("length_penalty", 0.0))
        non_expanding_bpe = bool(mth.get("non_expanding_bpe", False))
        preserve_leading_space = bool(mth.get("preserve_leading_space", False))
        block_midword_space = bool(mth.get("block_midword_space", False))
        verify_prefix_split = bool(mth.get("verify_prefix_split", False))
        need_tbls = block_midword_space or non_expanding_bpe or preserve_leading_space
        cont_tables = cont_tables_cached if need_tbls else None
        struct_mode = str(mth.get("struct_mode", "none"))
        alpha_struct = float(mth.get("alpha_struct", 0.0))
        eps_struct = float(mth.get("eps_struct", 1e-2))
        min_prob_struct = float(mth.get("min_prob_struct", 5e-3))
        rel_plausibility_struct = float(mth.get("rel_plausibility_struct", 0.0))

        base_out = out_root / mname / f"{method_name}.jsonl"
        out_path = shard_path(base_out, num_shards, shard_index)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        done_ids = {r["sample_id"] for r in load_jsonl(out_path)} if (resume and out_path.exists()) else set()
        mode = "a" if (resume and out_path.exists()) else "w"
        print(f"  -> method={method_name} (alpha={alpha}, eps={eps}, mc_only={mc_only}) cached={len(done_ids)}/{len(shard_recs)}", flush=True)

        t_start = time.perf_counter()
        with out_path.open(mode, encoding="utf8") as fout:
            for idx, rec in enumerate(shard_recs, 1):
                sid = rec["sample_id"]
                if sid in done_ids:
                    continue
                img = Image.open((bench_root / rec["image"]).resolve()).convert("RGB")
                task = rec.get("task", "text")
                max_new = int(max_new_map.get(task, 512))

                if arch == "ovis":
                    prompt = ovis_prompts.get(task, ovis_prompts["text"])
                    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
                    batch = processor.apply_chat_template(
                        msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
                    ).to(device)
                else:
                    prompt = rec.get("prompt") or "OCR:"
                    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
                    batch = processor.apply_chat_template(
                        msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
                        processor_kwargs={"images_kwargs": {"size": size_cfg}},
                    ).to(device)

                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                gids, n_chg = generate_hncd(
                    model,
                    batch,
                    eos_ids,
                    mc_mask,
                    alpha=alpha,
                    eps=eps,
                    max_new_tokens=max_new,
                    merge_size=merge_sz,
                    reference_mode=ref_mode,
                    dilation=dilation,
                    top_k=top_k,
                    min_prob=min_prob,
                    max_top1_gain=max_top1_gain,
                    max_gain_clip=max_gain_clip,
                    sharpness_ref=sharpness_ref,
                    length_penalty=length_penalty,
                    non_expanding_bpe=non_expanding_bpe,
                    preserve_leading_space=preserve_leading_space,
                    block_midword_space=block_midword_space,
                    verify_prefix_split=verify_prefix_split,
                    continuation_tables=cont_tables,
                    tokenizer=tok,
                    struct_vocab=struct_vocab_cached if (alpha_struct > 0.0 and task in ("table", "document")) else None,
                    struct_mode=struct_mode,
                    alpha_struct=alpha_struct,
                    eps_struct=eps_struct,
                    min_prob_struct=min_prob_struct,
                    rel_plausibility_struct=rel_plausibility_struct,
                )
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                dt = time.perf_counter() - t0

                row = {
                    "sample_id": sid,
                    "source": rec["source"],
                    "quadrant": rec["quadrant"],
                    "task": task,
                    "pred": processor.decode(gids, skip_special_tokens=True),
                    "n_tokens": len(gids),
                    "latency_s": round(dt, 4),
                    "triggers": n_chg,
                }
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                fout.flush()

                if idx % 50 == 0 or idx == len(shard_recs):
                    print(f"    [{mname}/{method_name}] {idx}/{len(shard_recs)} elapsed={time.perf_counter()-t_start:.1f}s", flush=True)

    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()


def write_summary_markdown(out_root: Path, scorecards: list[tuple[str, str, dict]]) -> Path:
    lines = [
        "# HNCD Server Evaluation Summary",
        "",
        "| Model | Method | Q1 Total | Q1 CHAOS | Q1 VisCGEC | Q2 Clear CER | Q3 Degraded CER | Table TEDS | Table TEDS-S | Latency Ratio |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mname, method_name, sc in scorecards:
        q1t = sc["Q1_faithful"]["total"]["faithful_recall"] * 100
        q1_src = sc["Q1_faithful"]["by_source"]
        chaos = q1_src.get("chaos_bench_block", {}).get("faithful_recall", 0.0) * 100
        vis = q1_src.get("viscgec", {}).get("faithful_recall", 0.0) * 100
        q2c = sc["Q2_normal_clear"]["total"]["mean_cer"]
        q3c = sc["Q3_degraded_normal"]["total"]["mean_cer"]
        tbl = sc.get("Q_table_teds", {}).get("total", {})
        teds = f"{tbl['mean_teds']*100:.2f}" if tbl.get("mean_teds") is not None else "-"
        tedss = f"{tbl['mean_teds_s']*100:.2f}" if tbl.get("mean_teds_s") is not None else "-"
        lat = sc["Q4_efficiency"].get("latency_ratio_vs_base")
        lat_str = f"{lat:.3f}x" if lat is not None else "1.000x"
        lines.append(f"| {mname} | {method_name} | {q1t:.2f}% | {chaos:.2f}% | {vis:.2f}% | {q2c:.4f} | {q3c:.4f} | {teds} | {tedss} | {lat_str} |")
    md_path = out_root / "summary.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf8")
    return md_path


def main():
    parser = argparse.ArgumentParser(description="Run YAML-configured HNCD evaluation.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--models", type=str, default="", help="Comma-separated model names to filter")
    parser.add_argument("--methods", type=str, default="", help="Comma-separated method names to filter")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--merge-only", action="store_true", help="Merge shard JSONLs and compute scorecards only")
    parser.add_argument("--dry-run", action="store_true", help="Validate YAML config, paths, and sharding without GPU")
    args = parser.parse_args()

    cfg = load_config(args.config)
    manifest = (REPO_ROOT / cfg["manifest"]).resolve()
    bench_root = (REPO_ROOT / cfg.get("bench_root", "data/benchmarks")).resolve()
    out_root = (REPO_ROOT / cfg["output_root"]).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    models = cfg["models"]
    if args.models:
        wanted = {m.strip() for m in args.models.split(",") if m.strip()}
        models = [m for m in models if m["name"] in wanted]
    methods = cfg["decoding"]["methods"]
    if args.methods:
        wanted = {m.strip() for m in args.methods.split(",") if m.strip()}
        methods = [m for m in methods if m["name"] in wanted]

    if args.dry_run:
        plan = {
            "experiment_name": cfg.get("experiment_name"),
            "manifest": str(manifest),
            "manifest_exists": manifest.exists(),
            "output_root": str(out_root),
            "models": [{"name": m["name"], "arch": m["arch"], "path": m["path"]} for m in models],
            "methods": methods,
            "num_shards": args.num_shards,
            "shard_index": args.shard_index,
        }
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return

    if not manifest.exists():
        if cfg.get("dataset_build", {}).get("enabled", False):
            import build_full_benchmark as bfb
            bfb.build_from_config(args.config)
        else:
            raise FileNotFoundError(f"Manifest not found: {manifest}")

    records = load_jsonl(manifest)

    if not args.merge_only:
        for mcfg in models:
            run_model_methods(
                cfg, mcfg, methods, records, out_root, bench_root,
                args.device, args.num_shards, args.shard_index,
            )

    if args.num_shards == 1 or args.merge_only:
        scorecards = []
        for mcfg in models:
            mname = mcfg["name"]
            base_path = out_root / mname / "baseline.jsonl"
            if args.num_shards > 1 and any(shard_path(base_path, args.num_shards, i).exists() for i in range(args.num_shards)):
                merge_shards(base_path, args.num_shards)
            for mth in methods:
                m_name = mth["name"]
                out_path = out_root / mname / f"{m_name}.jsonl"
                if args.num_shards > 1:
                    merge_shards(out_path, args.num_shards)
                if not out_path.exists():
                    continue
                ref_base = base_path if (m_name != "baseline" and base_path.exists()) else None
                sc = em.evaluate(manifest, out_path, ref_base)
                out_path.with_suffix(".score.json").write_text(json.dumps(sc, ensure_ascii=False, indent=2), encoding="utf8")
                scorecards.append((mname, m_name, sc))
        if scorecards:
            md = write_summary_markdown(out_root, scorecards)
            print(f"\nWrote summary table to {md}")
            print(md.read_text(encoding="utf8"))


if __name__ == "__main__":
    main()

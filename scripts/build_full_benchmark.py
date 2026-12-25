#!/usr/bin/env python3
"""Build full-scale (or custom YAML-configured) leak-free benchmark manifests from data/benchmarks/raw/.

Reuses the verified paragraph-strip croppers, Real5 homography aligner, and group_id + image-path
leakage checker from ``scripts/build_mini_suite.py``. By default, ``full`` builds explicitly exclude
all ``mini_paddle_dev.jsonl`` development groups so hyperparameter/method development never leaks into
full evaluation, and emit a globally disjoint ``full_train_pool.jsonl`` (disjoint from mini_dev,
mini_lock, and full_eval simultaneously) along with SHA-256 manifest fingerprints.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_mini_suite as bms  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf8") if line.strip()]


def build_from_config(cfg_path: Path, bench_root: Path | None = None) -> Path:
    from run_hncd_config import load_config

    cfg = load_config(cfg_path)
    original = (REPO_ROOT / cfg.get("bench_root", "data/benchmarks")).resolve()
    root = (REPO_ROOT / (bench_root or os.getenv("OCR_BENCH_ROOT") or original)).resolve()

    def relocate(name):
        path = (REPO_ROOT / name).resolve()
        return root / path.relative_to(original) if path.is_relative_to(original) else path

    previous = bms.BENCH_ROOT, bms.RAW_ROOT, bms.OUT_ROOT, bms.CROPS_DIR
    try:
        bms.BENCH_ROOT, bms.RAW_ROOT = root, root / "raw"
        return build(cfg_path, cfg, relocate)
    finally:
        bms.BENCH_ROOT, bms.RAW_ROOT, bms.OUT_ROOT, bms.CROPS_DIR = previous


def build(cfg_path, cfg, relocate):
    db = cfg.get("dataset_build", {})
    profile = db.get("profile", "full")
    manifest_path = relocate(cfg["manifest"])
    out_root = manifest_path.parent
    crops_dir = out_root / "crops"

    bms.OUT_ROOT = out_root
    bms.CROPS_DIR = crops_dir

    # Exclude development groups (e.g. mini_paddle_dev.jsonl) from blind full evaluation & train_pool
    default_excludes = ["data/benchmarks/mini_suite/mini_paddle_dev.jsonl"] if profile != "mini" else []
    exclude_paths = db.get("exclude_manifests", default_excludes)
    extra_disjoint: list[tuple[str, list[dict]]] = []
    exclude_groups: set[str] = set()
    for rel_p in exclude_paths:
        abs_p = relocate(rel_p)
        recs = load_jsonl(abs_p)
        if not recs:
            raise ValueError(f"Missing or empty exclusion manifest {abs_p}. Build mini first.")
        extra_disjoint.append((abs_p.stem, recs))
        exclude_groups.update(r["group_id"] for r in recs)

    # Also ensure train_pool never overlaps frozen mini_paddle_lock.jsonl if present
    mini_lock_path = bms.BENCH_ROOT / "mini_suite/mini_paddle_lock.jsonl"
    mini_lock_groups: set[str] = set()
    if profile != "mini" and mini_lock_path.exists():
        mini_lock_groups = {r["group_id"] for r in load_jsonl(mini_lock_path)}

    rng = random.Random(int(db.get("seed", 20261224)))
    out_root.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)

    chaos_dev_p, chaos_lock_p, chaos_dev_b, chaos_lock_b = bms.build_chaos(
        rng,
        dev_n=int(db.get("chaos_dev_pages", 0)),
        lock_n=int(db.get("chaos_lock_pages", 500)),
        exclude_groups=exclude_groups,
    )
    vis_dev, vis_lock, vis_pool = bms.build_viscgec(
        rng,
        typo_dev_n=int(db.get("viscgec_typo_dev", 0)),
        typo_lock_n=int(db.get("viscgec_typo_lock", 600)),
        norm_dev_n=int(db.get("viscgec_norm_dev", 0)),
        norm_lock_n=int(db.get("viscgec_norm_lock", 300)),
        exclude_groups=exclude_groups,
    )
    omni_dev_p, omni_lock_p, omni_dev_b, omni_lock_b, omni_pool, h_stats = bms.build_omnidoc_and_real5(
        rng,
        dev_pages_n=int(db.get("omnidoc_dev_pages", 0)),
        lock_pages_n=int(db.get("omnidoc_lock_pages", 448)),
        exclude_groups=exclude_groups,
    )
    syn_dev, syn_lock = bms.build_synth_ctrl()
    if exclude_groups:
        syn_dev = [r for r in syn_dev if r["group_id"] not in exclude_groups]
        syn_lock = [r for r in syn_lock if r["group_id"] not in exclude_groups]

    eval_blocks = chaos_lock_b + vis_lock + omni_lock_b + syn_lock
    eval_pages = chaos_lock_p + vis_lock + omni_lock_p + syn_lock
    dev_blocks = chaos_dev_b + vis_dev + omni_dev_b + syn_dev
    train_pool = [r for r in (vis_pool + omni_pool) if r["group_id"] not in mini_lock_groups]

    bms.verify_isolation(dev_blocks, eval_blocks, train_pool, extra_disjoint=extra_disjoint)
    bms.verify_isolation(dev_blocks, eval_pages, train_pool, extra_disjoint=extra_disjoint)

    eval_pages_path = out_root / f"{profile}_eval_pages.jsonl"
    train_pool_path = out_root / f"{profile}_train_pool.jsonl"
    bms.write_jsonl(eval_pages_path, eval_pages)
    if dev_blocks:
        bms.write_jsonl(out_root / f"{profile}_paddle_dev.jsonl", dev_blocks)
    bms.write_jsonl(train_pool_path, train_pool)

    bms.write_jsonl(manifest_path, eval_blocks)

    fingerprints = {
        manifest_path.name: sha256_file(manifest_path),
        eval_pages_path.name: sha256_file(eval_pages_path),
        train_pool_path.name: sha256_file(train_pool_path),
    }

    summary = {
        "config": str(cfg_path),
        "profile": profile,
        "seed": int(db.get("seed", 20261224)),
        "excluded_dev_groups": len(exclude_groups),
        "real5_homography_alignment": h_stats,
        "leakage_check": "PASSED (disjoint group_id and image paths across dev, eval, train_pool, and excluded manifests)",
        "sha256": fingerprints,
        "eval_blocks": bms.summarize(eval_blocks),
        "eval_pages": bms.summarize(eval_pages),
        "train_pool": bms.summarize(train_pool),
    }
    (out_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return manifest_path


def main():
    parser = argparse.ArgumentParser(description="Build full/custom benchmark manifests from a YAML config.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--bench-root", type=Path)
    args = parser.parse_args()
    build_from_config(args.config, args.bench_root)


if __name__ == "__main__":
    main()

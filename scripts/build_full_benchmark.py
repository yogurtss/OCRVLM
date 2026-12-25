#!/usr/bin/env python3
"""Build full-scale (or custom YAML-configured) leak-free benchmark manifests from data/benchmarks/raw/.

Reuses the verified paragraph-strip croppers, Real5 homography aligner, and group_id leakage checker
from ``scripts/build_mini_suite.py`` so mini and full suites share identical evaluation semantics.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_mini_suite as bms


def build_from_config(cfg_path: Path) -> Path:
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf8"))
    db = cfg.get("dataset_build", {})
    profile = db.get("profile", "full")
    manifest_path = (REPO_ROOT / cfg["manifest"]).resolve()
    out_root = manifest_path.parent
    crops_dir = out_root / "crops"

    if profile == "mini":
        bms.OUT_ROOT = out_root
        bms.CROPS_DIR = crops_dir
    else:
        bms.OUT_ROOT = out_root
        bms.CROPS_DIR = crops_dir

    rng = random.Random(int(db.get("seed", 20261224)))
    out_root.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)
    for old_png in crops_dir.glob("*.png"):
        old_png.unlink()

    chaos_dev_p, chaos_lock_p, chaos_dev_b, chaos_lock_b = bms.build_chaos(
        rng,
        dev_n=int(db.get("chaos_dev_pages", 0)),
        lock_n=int(db.get("chaos_lock_pages", 500)),
    )
    vis_dev, vis_lock, vis_pool = bms.build_viscgec(
        rng,
        typo_dev_n=int(db.get("viscgec_typo_dev", 0)),
        typo_lock_n=int(db.get("viscgec_typo_lock", 600)),
        norm_dev_n=int(db.get("viscgec_norm_dev", 0)),
        norm_lock_n=int(db.get("viscgec_norm_lock", 300)),
    )
    omni_dev_p, omni_lock_p, omni_dev_b, omni_lock_b, omni_pool, h_stats = bms.build_omnidoc_and_real5(
        rng,
        dev_pages_n=int(db.get("omnidoc_dev_pages", 0)),
        lock_pages_n=int(db.get("omnidoc_lock_pages", 448)),
    )
    syn_dev, syn_lock = bms.build_synth_ctrl()

    eval_blocks = chaos_lock_b + vis_lock + omni_lock_b + syn_lock
    eval_pages = chaos_lock_p + vis_lock + omni_lock_p + syn_lock
    dev_blocks = chaos_dev_b + vis_dev + omni_dev_b + syn_dev
    train_pool = vis_pool + omni_pool

    bms.verify_isolation(dev_blocks, eval_blocks, train_pool)

    bms.write_jsonl(manifest_path, eval_blocks)
    bms.write_jsonl(out_root / f"{profile}_eval_pages.jsonl", eval_pages)
    if dev_blocks:
        bms.write_jsonl(out_root / f"{profile}_paddle_dev.jsonl", dev_blocks)
    bms.write_jsonl(out_root / f"{profile}_train_pool.jsonl", train_pool)

    summary = {
        "config": str(cfg_path),
        "profile": profile,
        "seed": int(db.get("seed", 20261224)),
        "real5_homography_alignment": h_stats,
        "leakage_check": "PASSED (disjoint group_id across dev, eval, train_pool; all images verified)",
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
    args = parser.parse_args()
    build_from_config(args.config)


if __name__ == "__main__":
    main()

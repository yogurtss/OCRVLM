"""Unit tests verifying YAML server configs, dataset split safeguards, and dry-run entrypoints."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_mini_suite as bms
import run_hncd_config as rhc


def test_hncd_yaml_configs_parse_and_expand_env(monkeypatch):
    monkeypatch.setenv("OCR_MODEL_PADDLE18", "/custom/server/paddle18")
    for name in ("hncd_mini.yaml", "hncd_full.yaml"):
        cfg = rhc.load_config(REPO_ROOT / "configs" / name)
        assert cfg["decoding"]["methods"][0]["alpha"] == 0.0
        assert cfg["decoding"]["methods"][1]["alpha"] == 2.0
        assert cfg["decoding"]["methods"][1]["eps"] == 0.001
        paths = {m["name"]: m["path"] for m in cfg["models"]}
        assert paths["paddleocr_vl18"] == "/custom/server/paddle18"


def test_safe_crop_filename_stays_within_utf8_byte_limit():
    short = bms.safe_crop_filename("omnidoc", "page_001", "table0")
    assert short == "omnidoc_page_001_table0.png"

    long_cjk_stem = "scihub_学术文档测试超长标题_" + ("深度学习与视觉语言模型表格结构解析_" * 8) + "page_042"
    assert len(f"omnidoc_{long_cjk_stem}_formula0.png".encode("utf8")) > 255
    safe1 = bms.safe_crop_filename("omnidoc", long_cjk_stem, "formula0")
    safe2 = bms.safe_crop_filename("omnidoc", long_cjk_stem, "formula0")
    assert safe1 == safe2
    assert len(safe1.encode("utf8")) <= 180
    assert safe1.endswith("_formula0.png")


def test_hncd_and_unconfounded_hnsd_dry_runs_succeed():
    for cfg_name in ("configs/hncd_mini.yaml", "configs/hncd_full.yaml"):
        res = subprocess.run(
            [sys.executable, "scripts/run_hncd_config.py", "--config", cfg_name, "--dry-run"],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        data = json.loads(res.stdout)
        assert len(data["models"]) == 3
        assert len(data["methods"]) >= 2

    counts_by_mode = {}
    for mode in ("plain_sft", "plain_sft_notypo", "sft_ref_kl", "vcsd_2d", "hnsd_zero_typo", "hnsd_full"):
        res = subprocess.run(
            [sys.executable, "scripts/train_hnsd.py", "--config", "configs/hnsd_train.yaml", "--mode", mode, "--dry-run"],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        data = json.loads(res.stdout)
        assert data["mode"] == mode
        assert data["align_augmentation"] is True
        counts_by_mode[mode] = data["train_samples"]

    # Unconfounded sample parity checks:
    assert counts_by_mode["plain_sft"] == counts_by_mode["sft_ref_kl"] == counts_by_mode["vcsd_2d"] == counts_by_mode["hnsd_full"]
    assert counts_by_mode["plain_sft_notypo"] == counts_by_mode["hnsd_zero_typo"]
